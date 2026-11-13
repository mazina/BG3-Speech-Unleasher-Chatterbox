#include <windows.h>
#include <fstream>
#include <xaudio2.h>
#include <wrl/client.h>
#include <atomic>
#include <condition_variable>
#include <deque>
#include <map>
#include <mutex>
#include <thread>
#include <cmath>
#include "speech.h"
#include "native_audio.h"
#include "cancel.h"
#include "chatterbox/chatterbox.hpp"
using Microsoft::WRL::ComPtr;
namespace {
#ifdef MAZZLE_CHATTERBOX_CUDA
constexpr char BackendName[] = "onnx-cuda-language-cuda-decoder";

void LoadCudaRuntime(const std::filesystem::path& assets) {
    // Load the app-local dependencies by absolute path on the worker.
    // cuDNN loads its engines by name during the first inference.
    constexpr wchar_t const* libraries[] = {
        L"cudart64_12.dll", L"cublasLt64_12.dll", L"cublas64_12.dll",
        L"cufft64_11.dll", L"nvrtc-builtins64_128.dll", L"nvrtc64_120_0.dll",
        L"cudnn64_9.dll", L"cudnn_ops64_9.dll",
        L"cudnn_graph64_9.dll", L"cudnn_heuristic64_9.dll", L"cudnn_cnn64_9.dll",
        L"cudnn_adv64_9.dll", L"cudnn_engines_precompiled64_9.dll",
        L"cudnn_engines_runtime_compiled64_9.dll"
    };
    for (const auto name : libraries) {
        const auto path = assets / name;
        if (!LoadLibraryExW(path.c_str(), nullptr,
                            LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_DEFAULT_DIRS)) {
            const auto error = GetLastError();
            throw std::runtime_error("Cannot load CUDA runtime component " +
                                     path.filename().string() + " (Windows error " +
                                     std::to_string(error) + ")");
        }
    }
}
#else
constexpr char BackendName[] = "onnx-cpu-language-directml-decoder";
#endif
void Check(HRESULT hr){if(FAILED(hr))throw std::runtime_error("Windows audio error: "+std::to_string(uint32_t(hr)));}
struct Job {
 bool streaming=false,finished=false,starved=false;uint64_t revision=0;double firstAudioMs=0;Json cues=Json::array();std::vector<size_t> cueEnds;
 uint64_t id; Json request; std::atomic_bool cancelled=false; bool paused=false;
 std::filesystem::path audioPath; Json visemes;
 ~Job(){if(!audioPath.empty()){std::error_code ec;std::filesystem::remove(audioPath,ec);auto header=audioPath;header+=".json";std::filesystem::remove(header,ec);header+=".tmp";std::filesystem::remove(header,ec);}}
 std::string state="queued",error; double position=0,duration=0,generationMs=0; uint64_t samples=0;
};
std::string VoiceKey(const std::filesystem::path& path, uintmax_t size) {
 return path.string()+":"+std::to_string(size)+":"+std::to_string(std::filesystem::last_write_time(path).time_since_epoch().count());
}
bool Terminal(std::string const&s){return s=="completed"||s=="cancelled"||s=="failed";}
}
struct SpeechService::Impl {
 std::filesystem::path assets,data;
 std::mutex mutex; std::condition_variable cv;
 std::deque<std::shared_ptr<Job>> queue;
 std::map<uint64_t,std::shared_ptr<Job>> jobs;
 std::thread worker; bool stopping=false,warmupPending=true,preferredStream=false; uint64_t next=1;
 std::string state="idle",detail,modelVariant,warmupPhase; double warmupMs=0,modelLoadMs=0,decoderPrepareMs=0;std::string decoderMode; std::atomic_bool warmupCancelled=false;
 Impl(std::filesystem::path path,std::filesystem::path d):assets(std::move(path)),data(std::move(d)){if(data.empty())data=std::filesystem::temp_directory_path()/"MazzleChatterbox";std::filesystem::create_directories(data/"audio");{std::ifstream settings(data/"runtime.json");if(settings){auto config=Json::parse(settings,nullptr,false);if(config.is_object()&&config.contains("stream")&&config["stream"].is_boolean())preferredStream=config["stream"].get<bool>();}}worker=std::thread([this]{run();});}
 ~Impl(){ {std::lock_guard lock(mutex);stopping=true;warmupCancelled=true;for(auto&[id,j]:jobs)j->cancelled=true;}cv.notify_all();worker.join();}
 #include "streaming.inl"
 void run(){
  HRESULT com=CoInitializeEx(nullptr,COINIT_MULTITHREADED);
  std::unique_ptr<chatterbox::ChatterboxTTS> tts;
  std::map<std::string,chatterbox::Conditionals> voices;
#ifdef MAZZLE_CHATTERBOX_CUDA
  bool cudaLoaded = false;
#endif
  for(;;){
   std::shared_ptr<Job> job;bool stream=false;
   {std::unique_lock lock(mutex);cv.wait(lock,[&]{return stopping||warmupPending||!queue.empty();});if(stopping)break;if(warmupPending){warmupPending=false;job=std::make_shared<Job>();job->id=0;}else{job=queue.front();queue.pop_front();}if(job->cancelled)continue;job->state="preparing";stream=job->id==0?preferredStream:job->streaming;}
   synthesisCancelled=&job->cancelled;
   try {
    if(!tts){
     {std::lock_guard lock(mutex);state="loading";detail.clear();warmupPhase="model loading";}
     synthesisCancelled=&warmupCancelled;
     auto start=GetTickCount64();
#ifdef MAZZLE_CHATTERBOX_CUDA
     if (!cudaLoaded) {
         LoadCudaRuntime(assets);
         cudaLoaded = true;
     }
#endif
     tts=std::make_unique<chatterbox::ChatterboxTTS>(chatterbox::load_manifest(assets/"model"));
     {std::lock_guard lock(mutex);modelLoadMs=double(GetTickCount64()-start);modelVariant=tts->manifest().variant;}
#ifdef MAZZLE_CHATTERBOX_CUDA
     {std::lock_guard lock(mutex);state="warming";warmupPhase="reference voice";}
     const auto defaultVoice=assets/"model/default_voice.wav";
     const auto reference=chatterbox::read_wav_mono(defaultVoice.string());
     if(reference.samples.empty()||reference.samples.size()>size_t(reference.sample_rate)*30)
       throw std::runtime_error("Bundled reference voice must contain at most 30 seconds of audio");
     tts->prepare_conditionals(reference);
     voices[VoiceKey(defaultVoice,std::filesystem::file_size(defaultVoice))]=tts->conditionals();
     tts->warmup_inference([&](const std::string& phase){std::lock_guard lock(mutex);warmupPhase=phase;},stream);
#endif
     CheckSynthesisCancelled();
     {std::lock_guard lock(mutex);state="ready";warmupPhase="complete";warmupMs=double(GetTickCount64()-start);decoderMode=stream?"stream":"full";}
     synthesisCancelled=&job->cancelled;
    }
    const std::string mode=stream?"stream":"full";
    if(decoderMode!=mode){
      auto start=GetTickCount64();
      {std::lock_guard lock(mutex);state="warming";warmupPhase="switching decoder";}
      // Mode preparation belongs to the service, not to a cancellable utterance.
      synthesisCancelled=&warmupCancelled;
      tts->warmup_inference([&](const std::string& phase){std::lock_guard lock(mutex);warmupPhase=phase;},stream);
      {std::lock_guard lock(mutex);decoderPrepareMs=double(GetTickCount64()-start);decoderMode=mode;state="ready";warmupPhase="complete";}
      synthesisCancelled=&job->cancelled;
    }
    if(job->id==0){synthesisCancelled=nullptr;continue;}
    CheckSynthesisCancelled();
    auto voice=job->request.value("voice",std::string{});
    auto voicePath=voice.empty()?assets/"model/default_voice.wav":std::filesystem::u8path(voice);
    if(!voicePath.is_absolute())throw std::runtime_error("voice must be an absolute WAV path");
    std::error_code ec;auto size=std::filesystem::file_size(voicePath,ec);
    if(ec||size>16*1024*1024)throw std::runtime_error("Reference WAV is missing or exceeds 16 MiB");
    auto voiceKey=VoiceKey(voicePath,size);
    auto cached=voices.find(voiceKey);
    if(cached!=voices.end())tts->prepare_conditionals(cached->second);
    else {
    auto reference=chatterbox::read_wav_mono(voicePath.string());
    if(reference.samples.empty()||reference.samples.size()>size_t(reference.sample_rate)*30)throw std::runtime_error("Reference voice must contain at most 30 seconds of audio");
    tts->prepare_conditionals(reference);
    if(voices.size()>=4)voices.erase(voices.begin());
    voices.emplace(voiceKey,tts->conditionals());
    }
    CheckSynthesisCancelled();
    {std::lock_guard lock(mutex);job->state="synthesizing";}
    chatterbox::GenerationOptions options;
    bool turbo=tts->manifest().variant=="turbo";
    if(turbo){options.top_k=1000;options.top_p=0.95f;options.min_p=0;}
    options.max_new_tokens=job->request.value("max_tokens",400);
    options.temperature=job->request.value("temperature",0.8f);
    options.exaggeration=job->request.value("exaggeration",turbo?0.0f:0.5f);
    options.cfg_weight=job->request.value("cfg_weight",turbo?0.0f:0.5f);
    if(turbo&&(options.cfg_weight!=0||options.exaggeration!=0))throw std::runtime_error("Turbo requires cfg_weight=0 and exaggeration=0");
    options.seed=job->request.value("seed",uint64_t(0));
    if(job->request.value("stream",false)){runStreaming(job,*tts,options);synthesisCancelled=nullptr;continue;}
    auto start=GetTickCount64();auto audio=tts->generate(job->request.at("text").get<std::string>(),options);
    CheckSynthesisCancelled();
    if(audio.samples.empty()||audio.samples.size()>size_t(audio.sample_rate)*60)throw std::runtime_error("Invalid generated audio duration");
    for(auto sample:audio.samples)if(!std::isfinite(sample))throw std::runtime_error("Non-finite generated audio");
    {std::lock_guard lock(mutex);job->generationMs=double(GetTickCount64()-start);job->samples=audio.samples.size();job->duration=double(job->samples)/audio.sample_rate;job->finished=true;}
    if(job->request.value("await_start",false)){
     auto path=data/"audio"/(std::to_string(GetCurrentProcessId())+"-"+std::to_string(job->id)+".wav");
     job->audioPath=path;WriteWave(path,audio.samples,audio.sample_rate);
     if(job->request.value("lip_sync",std::string{})=="OVR2Viseme")job->visemes=AnalyzeVisemes(audio.samples,audio.sample_rate,assets);
     std::unique_lock lock(mutex);job->state="ready";cv.wait(lock,[&]{return stopping||job->cancelled||!job->paused;});
     if(stopping||job->cancelled)throw std::runtime_error("Speech cancelled before playback");
    }
    ComPtr<IXAudio2> engine; Check(XAudio2Create(&engine,0,XAUDIO2_DEFAULT_PROCESSOR));
    IXAudio2MasteringVoice* master=nullptr;Check(engine->CreateMasteringVoice(&master));
    IXAudio2SourceVoice* source=nullptr;
    try {
     WAVEFORMATEX format{};format.wFormatTag=WAVE_FORMAT_IEEE_FLOAT;format.nChannels=1;format.nSamplesPerSec=audio.sample_rate;format.wBitsPerSample=32;format.nBlockAlign=4;format.nAvgBytesPerSec=audio.sample_rate*4;
     Check(engine->CreateSourceVoice(&source,&format));
     Check(source->SetVolume(job->request.value("volume",1.0f)));
     XAUDIO2_BUFFER buffer{};buffer.Flags=XAUDIO2_END_OF_STREAM;buffer.AudioBytes=UINT32(audio.samples.size()*sizeof(float));buffer.pAudioData=reinterpret_cast<BYTE const*>(audio.samples.data());Check(source->SubmitSourceBuffer(&buffer));
     bool playing=false;
     for(;;){
      bool quit=false;
      {std::lock_guard lock(mutex);
       if(job->cancelled||stopping){source->Stop();job->state="cancelled";quit=true;}
       else {
        if(job->paused&&playing){Check(source->Stop());playing=false;}
        if(!job->paused&&!playing){Check(source->Start());playing=true;}
        XAUDIO2_VOICE_STATE snapshot{};source->GetState(&snapshot);
        job->position=std::min(job->duration,double(snapshot.SamplesPlayed)/audio.sample_rate);
        job->state=job->paused?"paused":"playing";
        if(!snapshot.BuffersQueued){job->state="completed";job->position=job->duration;quit=true;}
       }
      }
      if(quit)break;
      std::unique_lock lock(mutex);cv.wait_for(lock,std::chrono::milliseconds(10));
     }
    }catch(...){if(source)source->DestroyVoice();master->DestroyVoice();throw;}
    source->DestroyVoice();master->DestroyVoice();
   }catch(std::exception const&e){std::lock_guard lock(mutex);job->state=job->cancelled?"cancelled":"failed";if(!job->cancelled)job->error=e.what();if(state!="ready"){tts.reset();voices.clear();decoderMode.clear();state="failed";detail=e.what();}}
   synthesisCancelled=nullptr;
  }
  tts.reset();if(SUCCEEDED(com))CoUninitialize();
 }
};
SpeechService::SpeechService(std::filesystem::path assets,std::filesystem::path data):impl(std::make_unique<Impl>(std::move(assets),std::move(data))){}
SpeechService::~SpeechService()=default;
uint64_t SpeechService::speak(Json const&r){
 if(!r.is_object()||!r.contains("text")||!r["text"].is_string())throw std::runtime_error("text string required");
 auto text=r["text"].get<std::string>();if(text.empty()||text.size()>2000||text.find('\0')!=std::string::npos)throw std::runtime_error("text must contain 1-2000 UTF-8 bytes without NUL");
 for(auto const&[key,value]:r.items())if(key!="text"&&key!="voice"&&key!="volume"&&key!="max_tokens"&&key!="temperature"&&key!="exaggeration"&&key!="cfg_weight"&&key!="seed"&&key!="await_start"&&key!="lip_sync"&&key!="stream")throw std::runtime_error("Unknown option: "+key);
 if(r.contains("voice")&&(!r["voice"].is_string()||r["voice"].get<std::string>().find('\0')!=std::string::npos))throw std::runtime_error("voice must be a WAV path string");
 auto number=[&](char const*k,double low,double high){if(r.contains(k)&&(!r[k].is_number()||!std::isfinite(r[k].get<double>())||r[k].get<double>()<low||r[k].get<double>()>high))throw std::runtime_error(std::string("Invalid ")+k);};
 number("volume",0,1);number("temperature",0.05,2);number("exaggeration",0,1);number("cfg_weight",0,1);number("max_tokens",1,1000);number("seed",0,4294967295.0);
 for(auto k:{"max_tokens","seed"})if(r.contains(k)&&!r[k].is_number_integer())throw std::runtime_error(std::string(k)+" must be an integer");
 if(r.contains("stream")&&!r["stream"].is_boolean())throw std::runtime_error("stream must be boolean");
 if(r.contains("await_start")&&!r["await_start"].is_boolean())throw std::runtime_error("await_start must be boolean");
 if(r.contains("lip_sync")&&(!r["lip_sync"].is_string()||(r["lip_sync"]!="Audio2Face"&&r["lip_sync"]!="OVR2Viseme")))throw std::runtime_error("Invalid lip_sync");
 std::lock_guard lock(impl->mutex);
 size_t active=0;for(auto const&[id,j]:impl->jobs)if(!Terminal(j->state))++active;
 if(active>=4)throw std::runtime_error("Speech queue full (four outstanding requests)");
 while(impl->jobs.size()>=32){auto it=std::find_if(impl->jobs.begin(),impl->jobs.end(),[](auto const&p){return Terminal(p.second->state);});if(it==impl->jobs.end())break;impl->jobs.erase(it);}
 auto job=std::make_shared<Job>();job->id=impl->next++;job->request=r;job->streaming=r.value("stream",false);job->paused=r.value("await_start",false);impl->jobs[job->id]=job;impl->queue.push_back(job);impl->cv.notify_all();return job->id;
}
Json SpeechService::poll(uint64_t id,uint64_t afterRevision){
 std::lock_guard lock(impl->mutex);auto it=impl->jobs.find(id);if(it==impl->jobs.end())return {{"id",id},{"state","missing"}};
 auto&j=*it->second;
 if(afterRevision>j.revision)throw std::runtime_error("Poll revision exceeds request revision");
 Json cues=Json::array();
 size_t offset=afterRevision?j.cueEnds.at(size_t(afterRevision-1)):0;
 for(size_t i=offset;i<j.cues.size();++i)cues.push_back(j.cues[i]);
 return {{"id",id},{"state",j.state},{"detail",j.error},{"position",j.position},{"duration",j.duration},{"samples",j.samples},{"generation_ms",j.generationMs},{"streaming",j.streaming},{"lip_sync",j.request.value("lip_sync",std::string{})},{"stream_identity",std::to_string(GetCurrentProcessId())+":"+std::to_string(j.id)},{"finished",j.finished},{"starved",j.starved},{"revision",j.revision},{"first_audio_ms",j.firstAudioMs},{"cue_count",j.cues.size()},{"cues",std::move(cues)},{"audio_path",j.state=="ready"||j.state=="playing"||j.state=="paused"||j.state=="completed"?j.audioPath.string():std::string{}}};
}
SpeechService::Clock SpeechService::clock(uint64_t id){
 std::lock_guard lock(impl->mutex);auto it=impl->jobs.find(id);if(it==impl->jobs.end())throw std::runtime_error("Speech request was released");
 auto&j=*it->second;return {j.position,j.state,j.starved};
}
void SpeechService::configure(bool stream){
 std::lock_guard lock(impl->mutex);
 if(impl->preferredStream==stream)return;
 auto temporary=impl->data/"runtime.json.tmp",target=impl->data/"runtime.json";
 {std::ofstream out(temporary);out<<Json{{"stream",stream}}.dump();out.close();if(!out)throw std::runtime_error("Cannot save decoder preference");}
 if(!MoveFileExW(temporary.c_str(),target.c_str(),MOVEFILE_REPLACE_EXISTING))throw std::runtime_error("Cannot replace decoder preference");
 impl->preferredStream=stream;impl->warmupPending=true;impl->cv.notify_all();
}
Json SpeechService::status(){std::lock_guard lock(impl->mutex);size_t outstanding=0;for(auto const&[id,j]:impl->jobs)if(!Terminal(j->state))++outstanding;return {{"api_version",4},{"state",impl->state},{"detail",impl->detail},{"backend",BackendName},{"variant",impl->modelVariant},{"threads",2},{"warmup_ms",impl->warmupMs},{"model_load_ms",impl->modelLoadMs},{"warmup_phase",impl->warmupPhase},{"decoder_mode",impl->decoderMode},{"preferred_stream",impl->preferredStream},{"decoder_prepare_ms",impl->decoderPrepareMs},{"outstanding",outstanding}};}
void SpeechService::cancel(uint64_t id){std::lock_guard lock(impl->mutex);auto it=impl->jobs.find(id);if(it!=impl->jobs.end()&&!Terminal(it->second->state)){it->second->cancelled=true;if(it->second->state=="queued")it->second->state="cancelled";}impl->queue.erase(std::remove_if(impl->queue.begin(),impl->queue.end(),[](auto const&j){return j->cancelled.load();}),impl->queue.end());impl->cv.notify_all();}
void SpeechService::pause(uint64_t id,bool value){std::lock_guard lock(impl->mutex);auto it=impl->jobs.find(id);if(it==impl->jobs.end()||Terminal(it->second->state))throw std::runtime_error("No active speech request");it->second->paused=value;impl->cv.notify_all();}
void SpeechService::reset(){std::lock_guard lock(impl->mutex);for(auto&[id,j]:impl->jobs)j->cancelled=true;impl->queue.clear();impl->jobs.clear();impl->cv.notify_all();}

Json SpeechService::timeline(uint64_t id){std::lock_guard lock(impl->mutex);auto it=impl->jobs.find(id);if(it==impl->jobs.end()||(it->second->state!="ready"&&it->second->state!="playing"&&it->second->state!="paused"&&it->second->state!="completed")||it->second->visemes.is_null())throw std::runtime_error("Viseme timing is not ready");return it->second->visemes;}
void SpeechService::release(uint64_t id){cancel(id);std::lock_guard lock(impl->mutex);impl->jobs.erase(id);}

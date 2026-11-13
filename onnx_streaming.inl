
std::filesystem::path streamRoot_,decoderPath_;
Ort::SessionOptions decoderOptions_;
std::unique_ptr<Ort::Session> streamFlow_,streamFinal_;
std::unique_ptr<Ort::Allocator> streamAllocator_;
bool languageWarm_=false,decoderWarm_=false,streamWarm_=false;
void load_decoder(){
 if(decoder_)return;
 decoder_=std::make_unique<Ort::Session>(env_,decoderPath_.c_str(),decoderOptions_);
 decoder_outputs_=output_names(*decoder_,allocator_);
}
void load_streaming(){
 if(streamFlow_)return;
 Ort::SessionOptions opts;opts.SetIntraOpNumThreads(2);opts.SetGraphOptimizationLevel(ORT_ENABLE_ALL);
#ifdef MAZZLE_CHATTERBOX_CUDA
 append_cuda(opts);
#endif
 auto flow=std::make_unique<Ort::Session>(env_,(streamRoot_/"stream_decoder.onnx").c_str(),opts);
 auto final=std::make_unique<Ort::Session>(env_,(streamRoot_/"stream_decoder_final.onnx").c_str(),opts);
 streamFlow_=std::move(flow);streamFinal_=std::move(final);
 auto memory=stream_memory();streamAllocator_=std::make_unique<Ort::Allocator>(*streamFlow_,memory);
}
struct StreamState {
 size_t offset=0;
 std::vector<Ort::Value> reference;
 Ort::Value mel{nullptr},source{nullptr};
 std::vector<float> speech;
};
Ort::MemoryInfo stream_memory() {
#ifdef MAZZLE_CHATTERBOX_CUDA
 return Ort::MemoryInfo("Cuda",OrtDeviceAllocator,0,OrtMemTypeDefault);
#else
 return Ort::MemoryInfo::CreateCpu(OrtDeviceAllocator,OrtMemTypeCPU);
#endif
}
template<class T> Ort::Value stream_upload(std::span<const T> data,std::vector<int64_t> const&shape){
 auto value=Ort::Value::CreateTensor<T>(*streamAllocator_,shape.data(),shape.size());
 if(!data.empty()) {
#ifdef MAZZLE_CHATTERBOX_CUDA
  using Copy=int(*)(void*,void const*,size_t,int);
  auto copy=reinterpret_cast<Copy>(GetProcAddress(GetModuleHandleW(L"cudart64_12.dll"),"cudaMemcpy"));
  if(!copy||copy(value.GetTensorMutableData<T>(),data.data(),data.size_bytes(),1)!=0)throw Error("Streaming reference GPU upload failed");
#else
  std::copy(data.begin(),data.end(),value.GetTensorMutableData<T>());
#endif
 }
 return value;
}
StreamState stream_state(SpeakerEmbedding const&speaker) {
 StreamState s;
 auto const&ref=speaker.ints.at("audio_tokens");
 s.reference.push_back(stream_upload<int64_t>(ref,{1,int64_t(ref.size())}));
 s.reference.push_back(stream_upload<float>(speaker.floats.at("speaker_features"),speaker.shapes.at("speaker_features")));
 s.reference.push_back(stream_upload<float>(speaker.floats.at("speaker_embeddings"),speaker.shapes.at("speaker_embeddings")));
 s.mel=stream_upload<float>({},{1,80,0});s.source=stream_upload<float>({},{1,1,0});
 return s;
}
std::vector<float> stream_chunk(std::span<const int64_t> tokens,bool final,StreamState& s){
 CheckSynthesisCancelled();
 int64_t shape[]={1,int64_t(tokens.size())},offset[]={int64_t(s.offset*2)},scalar[]={1};
 auto token=Ort::Value::CreateTensor<int64_t>(memory_,const_cast<int64_t*>(tokens.data()),tokens.size(),shape,2);
 auto start=Ort::Value::CreateTensor<int64_t>(memory_,offset,1,scalar,1);
 auto&session=*(final?streamFinal_:streamFlow_);
 Ort::IoBinding binding(session);
 binding.BindInput("flow/tokens",token);
 binding.BindInput("flow/prompt_tokens",s.reference[0]);
 binding.BindInput("flow/prompt_features",s.reference[1]);
 binding.BindInput("flow/embedding",s.reference[2]);
 binding.BindInput("mel_offset",start);binding.BindInput("cache_mel",s.mel);binding.BindInput("cache_source",s.source);
 auto device=stream_memory();
 binding.BindOutput("wave/audio",memory_);binding.BindOutput("next_mel",device);binding.BindOutput("next_source",device);
 binding.SynchronizeInputs();session.Run(Ort::RunOptions{},binding);binding.SynchronizeOutputs();
 auto outputs=binding.GetOutputValues();
 auto audio=copy_float_tensor(outputs[0]).data;
 constexpr size_t overlap=3840;
 // Fixed coefficients, matching the original port's Hamming overlap exactly.
 static const auto window=[] {std::array<float,overlap*2> w{};for(size_t i=0;i<w.size();++i)w[i]=float(.54-.46*std::cos(2*3.14159265358979323846*i/(w.size()-1)));return w;}();
 if(!s.speech.empty()){
  if(audio.size()<overlap)throw Error("Short streaming overlap");
  for(size_t i=0;i<overlap;++i)audio[i]=audio[i]*window[i]+s.speech[i]*window[i+overlap];
 }
 if(!final){
  if(audio.size()<overlap)throw Error("Short streaming output");
  s.mel=std::move(outputs[1]);s.source=std::move(outputs[2]);
  s.speech.assign(audio.end()-overlap,audio.end());audio.resize(audio.size()-overlap);s.offset+=25;
 }
 return audio;
}

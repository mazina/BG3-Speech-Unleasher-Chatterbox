#pragma once
// Port of S3GenStreamer, wuxuedaifu/vllm-chatterbox-stream
// revision 0414a337f5bc15467639a1f06eeb76795580daa4. See STREAMING_LICENSE.txt.
#include <vector>
#include <cstdint>
#include <span>
#include <functional>
#include <cmath>
#include <stdexcept>
#include <algorithm>
namespace native_stream {
struct Mel { size_t frames=0; std::vector<float> data; }; // channel-major [1,80,T]
struct Wave { std::vector<float> audio, source; };
class Decoder {
public:
 using Flow=std::function<Mel(std::span<const int64_t>,bool)>;
 using Vocoder=std::function<Wave(Mel const&,std::span<const float>)>;
 Decoder(Flow flow,Vocoder vocoder,size_t firstHop=25):flow_(flow),vocoder_(vocoder),firstHop_(firstHop) {
  if(!firstHop)throw std::runtime_error("Empty streaming hop");
 }
 size_t nextNeed() const {return offset_+(offset_?25:firstHop_)+3;}
 std::vector<float> push(std::span<const int64_t> tokens,bool final) {
  if(done_||tokens.size()<seen_)throw std::runtime_error("Invalid streaming token order");
  seen_=tokens.size();
  if(!final&&tokens.size()<nextNeed())return {};
  auto mel=flow_(final?tokens:tokens.first(nextNeed()),final);
  if(mel.data.size()!=80*mel.frames||mel.frames<offset_*2)throw std::runtime_error("Invalid streaming mel shape");
  auto start=offset_*2;Mel input;input.frames=cacheMel_.frames+mel.frames-start;input.data.resize(80*input.frames);
  for(size_t c=0;c<80;++c){
   if(cacheMel_.frames)std::copy_n(cacheMel_.data.data()+c*cacheMel_.frames,cacheMel_.frames,input.data.data()+c*input.frames);
   std::copy(mel.data.begin()+c*mel.frames+start,mel.data.begin()+(c+1)*mel.frames,input.data.begin()+c*input.frames+cacheMel_.frames);
  }
  auto wave=vocoder_(input,cacheSource_);
  if(!cacheSpeech_.empty()){
   if(wave.audio.size()<overlap)throw std::runtime_error("Short streaming overlap");
   for(size_t i=0;i<overlap;++i){
    auto window=[](size_t n){return .54-.46*std::cos(2*3.14159265358979323846*n/(2*overlap-1));};
    wave.audio[i]=float(wave.audio[i]*window(i)+cacheSpeech_[i]*window(i+overlap));
   }
  }
  if(!final){
   if(input.frames<8||wave.audio.size()<overlap||wave.source.size()<overlap)throw std::runtime_error("Short streaming cache");
   cacheMel_.frames=8;cacheMel_.data.resize(80*8);
   for(size_t c=0;c<80;++c)std::copy_n(input.data.data()+(c+1)*input.frames-8,8,cacheMel_.data.data()+c*8);
   cacheSource_.assign(wave.source.end()-overlap,wave.source.end());
   cacheSpeech_.assign(wave.audio.end()-overlap,wave.audio.end());
   wave.audio.resize(wave.audio.size()-overlap);offset_+=offset_?25:firstHop_;
  }else done_=true;
  return wave.audio;
 }
private:
 static constexpr size_t overlap=8*480;
 Flow flow_;Vocoder vocoder_;size_t firstHop_,offset_=0,seen_=0;bool done_=false;
 Mel cacheMel_;std::vector<float> cacheSource_,cacheSpeech_;
};
}

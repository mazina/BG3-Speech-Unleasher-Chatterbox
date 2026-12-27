#pragma once
#include <windows.h>
#include <bcrypt.h>
#include <array>
#include <filesystem>
#include <vector>
#include <cstdint>
#include <climits>
#include <stdexcept>
#include <cstring>
#include <fstream>
#include <cmath>
#include <algorithm>
#pragma comment(lib,"bcrypt.lib")
namespace mazzle::voice_cache {
inline std::array<uint8_t,32> digest(const void* data,size_t bytes) {
    std::array<uint8_t,32> hash{};
    if(bytes>ULONG_MAX || BCryptHash(BCRYPT_SHA256_ALG_HANDLE,nullptr,0,
        (PUCHAR)data,ULONG(bytes),hash.data(),ULONG(hash.size()))<0)
        throw std::runtime_error("Voice cache hash failed");
    return hash;
}
inline std::string hex(const std::array<uint8_t,32>& hash) {
    const char* digits="0123456789abcdef";std::string text;
    for(auto byte:hash){text+=digits[byte>>4];text+=digits[byte&15];}return text;
}
// Format revision includes the conditioning algorithm. Model metadata is read
// once on engine creation, avoiding a second multi-gigabyte model read at startup.
inline std::string model_identity(const std::filesystem::path& assets) {
    std::string key="vulkan-turbo-conditioning-v2";
    for(auto name:{"chatterbox-t3-turbo.gguf","chatterbox-s3gen.gguf"}) {
        auto path=assets/"model"/name;
        key+=std::string(":")+name+":"+std::to_string(std::filesystem::file_size(path))+":"+
            std::to_string(std::filesystem::last_write_time(path).time_since_epoch().count());
    }return key;
}
inline std::filesystem::path path(const std::filesystem::path& root,const std::string& model,
                                   const std::vector<uint8_t>& wav) {
    auto key=model+":"+hex(digest(wav.data(),wav.size()));
    return root/(hex(digest(key.data(),key.size()))+".voicecache");
}
template<class Voice> bool valid(const Voice& v,size_t speakerSize) {
    if(v.speaker.size()!=speakerSize || v.embedding.size()!=192 ||
       v.conditioningTokens.empty() || v.conditioningTokens.size()>375 ||
       v.promptTokens.empty() || v.promptTokens.size()>250 ||
       v.features.size()!=v.promptTokens.size()*160)return false;
    for(auto values:{&v.speaker,&v.embedding,&v.features})
        for(float x:*values)if(!std::isfinite(x))return false;
    for(auto values:{&v.conditioningTokens,&v.promptTokens})
        for(int x:*values)if(x<0||x>=6561)return false;
    return true;
}
template<class Voice> bool read(const std::filesystem::path& file,Voice& out,size_t speakerSize) {
    try {
        auto size=std::filesystem::file_size(file);
        if(size<52 || size>1024*1024)return false;
        std::vector<uint8_t> bytes(size);std::ifstream in(file,std::ios::binary);
        if(!in.read((char*)bytes.data(),bytes.size()))return false;
        auto hash=digest(bytes.data(),bytes.size()-32);
        if(std::memcmp(hash.data(),bytes.data()+bytes.size()-32,32))return false;
        std::array<uint32_t,5> n{};std::memcpy(n.data(),bytes.data(),20);
        if(n[0]!=speakerSize||n[1]==0||n[1]>375||n[2]==0||n[2]>250||n[3]!=n[2]*160||n[4]!=192)return false;
        size_t total=0;for(auto count:n)total+=count;
        if(20+4*total+32!=bytes.size())return false;
        Voice v;size_t offset=20;
        auto copy=[&](auto& target,size_t count){target.resize(count);std::memcpy(target.data(),bytes.data()+offset,count*4);offset+=count*4;};
        copy(v.speaker,n[0]);copy(v.conditioningTokens,n[1]);copy(v.promptTokens,n[2]);copy(v.features,n[3]);copy(v.embedding,n[4]);
        if(!valid(v,speakerSize))return false;
        out=std::move(v);return true;
    }catch(const std::exception&){return false;}
}
template<class Voice> bool write(const std::filesystem::path& file,const Voice& v) {
    std::filesystem::path tmp=file;tmp+=L".tmp-"+std::to_wstring(GetCurrentProcessId());
    try {
        std::vector<uint8_t> bytes;
        auto append=[&](const void* data,size_t count){auto p=(const uint8_t*)data;bytes.insert(bytes.end(),p,p+count);};
        std::array<uint32_t,5> n{uint32_t(v.speaker.size()),uint32_t(v.conditioningTokens.size()),uint32_t(v.promptTokens.size()),uint32_t(v.features.size()),uint32_t(v.embedding.size())};
        append(n.data(),20);
        append(v.speaker.data(),n[0]*4);append(v.conditioningTokens.data(),n[1]*4);append(v.promptTokens.data(),n[2]*4);append(v.features.data(),n[3]*4);append(v.embedding.data(),n[4]*4);
        auto hash=digest(bytes.data(),bytes.size());append(hash.data(),hash.size());
        std::filesystem::create_directories(file.parent_path());
        {std::ofstream stream(tmp,std::ios::binary|std::ios::trunc);stream.write((char*)bytes.data(),bytes.size());stream.close();if(!stream)throw std::runtime_error("Voice cache write failed");}
        if(!MoveFileExW(tmp.c_str(),file.c_str(),MOVEFILE_REPLACE_EXISTING))throw std::runtime_error("Voice cache publish failed");
        return true;
    }catch(const std::exception&){std::error_code ec;std::filesystem::remove(tmp,ec);return false;}
}
}

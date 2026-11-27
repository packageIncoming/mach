#pragma once
#include "shared.hpp"
#include <span>
#include <string>
#include <sys/mman.h>
#include <utility>

enum class GGUFFileStatus
{
    VALID,
    BAD_OPEN,
    BAD_MAGIC,
    BAD_VERSION,
    BAD_EMPTY,
    BAD_TRUNC_HEADER,
    BAD_UNKNOWN,
    BAD_REG_FILE,   
    NONE,
};

class GGUF_File
{
    private:
    std::string path;
    std::span<const u8> buf;
    GGUFFileStatus status  = GGUFFileStatus::NONE;
    int error_code = 0; //  not valid when not in a BAD_* state
    u32 version = 0;
    u32 tensor_count;
    u64 metadata_entry_count;
    
    void init();
    u64 extract_u64(u64 offset );
    u32 extract_u32(u64 offset );
    u16 extract_u16(u64 offset );
    u8 extract_u8(u64 offset );

    public:
    bool ready() {return status == GGUFFileStatus::VALID;}
    void perror();  //  prints error based on what bad state it's in (state not VALID)

    GGUF_File(std::string p): path{p} {init();};

    ~GGUF_File() 
    {  //  RAII destructor
        if (!buf.empty()) {
            munmap(const_cast<u8*>(buf.data()), buf.size());
        }
    }

    // delete copy operations to prevent double-free / double-munmap
    GGUF_File(const GGUF_File&) = delete;
    GGUF_File& operator=(const GGUF_File&) = delete;

    GGUF_File(GGUF_File&& other) noexcept   //  move ops
        : path{std::move(other.path)}, buf{other.buf}, status{other.status} 
    {
        other.buf = {};
        other.status = GGUFFileStatus::NONE;
    }

    GGUF_File& operator=(GGUF_File&& other) noexcept 
    {
        if (this != &other) {
            if (!buf.empty()) {
                munmap(const_cast<u8*>(buf.data()), buf.size());
            }
            path = std::move(other.path);
            buf = other.buf;
            status = other.status;

            other.buf = {};
            other.status = GGUFFileStatus::NONE;
        }
        return *this;
    }

    bool ready() const { return status == GGUFFileStatus::VALID; }
    u64 size() const {return buf.size();}
    std::span<const u8> data() const { return buf; }

    u32 get_tensor_count() {return tensor_count;}
    u64 get_metadata_entry_count() {return metadata_entry_count;}
    u32 get_version() {return version;}
};
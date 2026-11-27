
#include "loader.hpp"
#include <cstring>
#include <fcntl.h>
#include <cstdio>
#include <iostream>
#include <sys/stat.h>
#include <unistd.h>

void GGUF_File::init()
{
    //  verify path
    struct stat st;
    int fd =  open(path.data(), O_RDONLY); 
    if (fd < 0 || fstat(fd, &st) != 0)
    {
        //  failed open
        status = GGUFFileStatus::BAD_OPEN;
        error_code = errno;
        return;
    }
    //  make sure whats opened is a file not directory
    if (!S_ISREG(st.st_mode)) {
        close(fd);
        status = GGUFFileStatus::BAD_REG_FILE;
        return;
    }
    //  mmap and setup span
    size_t fsize = st.st_size;
    if (fsize <24)
    {
        status = GGUFFileStatus::BAD_EMPTY;
        return;
    }
    void* addr = mmap(nullptr, fsize, PROT_READ, MAP_PRIVATE, fd, 0);
    if (addr == MAP_FAILED) {
        status = GGUFFileStatus::BAD_OPEN;
        error_code = errno;
        return;
    }
    buf = std::span{static_cast<const u8*>(addr), fsize};
    //  check size (if <24 then ends inside header)
    if (buf.size() < 24)
    {
        status = GGUFFileStatus::BAD_TRUNC_HEADER;
        return;
    }
    //  read the header

    //  verify GGUF magic
    u32 magic = extract_u32(0x0);
    if (magic != 0x46554747)
    {
        //  invalid magic
        status = GGUFFileStatus::BAD_MAGIC;
        return;
    }
    //  verify version == 3
    version = extract_u32(0x4);
    if (version != 3)
    {
        //  invalid version
        status = GGUFFileStatus::BAD_VERSION;
        return;
    }
    //  read tensor count
    tensor_count = extract_u64(0x8);
    //  read metadata entry count
    metadata_entry_count = extract_u64(0x10);
    //  all is done, set status to VALID
    status = GGUFFileStatus::VALID;
}

u64 GGUF_File::extract_u64(u64 offset )
{
    u64 out = 0;

    //  buf is in bytes so we extract byte by byte little-endian
    auto start = buf.begin() + offset;
    for(u64 i = 0; i < 8; ++i)
    {
        out |= static_cast<u64>(static_cast<u8>(*(start + i))) << (i * 8);
    }

    return out;
}

u32 GGUF_File::extract_u32(u64 offset )
{
    u64 out = 0;

    //  buf is in bytes so we extract byte by byte little-endian
    auto start = buf.begin() + offset;
    for(u64 i = 0; i < 4; ++i)
    {
        out |= static_cast<u64>(static_cast<u8>(*(start + i))) << (i * 8);
    }

    return out;
}

u16 GGUF_File::extract_u16(u64 offset )
{
    u64 out = 0;

    //  buf is in bytes so we extract byte by byte little-endian
    auto start = buf.begin() + offset;
    for(u64 i = 0; i < 2; ++i)
    {
        out |= static_cast<u64>(static_cast<u8>(*(start + i))) << (i * 8);
    }

    return out;
}

u8 GGUF_File::extract_u8(u64 offset )
{
    u64 out = 0;

    //  buf is in bytes so we extract byte by byte little-endian
    auto start = buf.begin() + offset;
    for(u64 i = 0; i < 1; ++i)
    {
        out |= static_cast<u64>(static_cast<u8>(*(start + i))) << (i * 8);
    }

    return out;
}

void GGUF_File::perror()
{
    switch(status)
    {
        case GGUFFileStatus::BAD_OPEN:
            std::cerr << "mach: " << path << ": cannot open: " << strerror(error_code) << "\n";
            break;
        case GGUFFileStatus::BAD_MAGIC:
            std::cerr << "mach: " << path << ": not a GGUF file (bad magic)\n";
            break;
        case GGUFFileStatus::BAD_VERSION:
            std::cerr << "mach: " << path << ": unsupported GGUF version " << version << " (only 3 is supported)\n";
            break;
        case GGUFFileStatus::BAD_EMPTY:
            std::cerr << "mach: " << path << ": not a GGUF file (too short)\n";
            break;
        case GGUFFileStatus::BAD_TRUNC_HEADER:
            std::cerr << "mach: " << path << ": file ends inside the header\n";
            break;
        case GGUFFileStatus::BAD_UNKNOWN:
            std::cerr<< "mach: " << path << ": unknown error\n";
            break;
        case GGUFFileStatus::BAD_REG_FILE:
            std::cerr <<  "mach: " << path << ": cannot open: not a regular file\n";
            break;
        default:
            break;
    }
}
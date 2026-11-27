#pragma once
#include "shared.hpp"
#include <span>
#include <string>
#include <string_view>
#include <sys/mman.h>
#include <unordered_map>
#include <utility>
#include <vector>

enum class GGUFFileStatus
{
    VALID,
    BAD_OPEN,
    BAD_MAGIC,
    BAD_VERSION,
    BAD_SHORT,
    BAD_TRUNC_HEADER,
    BAD_UNKNOWN,
    BAD_REG_FILE,   
    NONE,
};

struct OOBException
{
    u64 addr;
};

struct MetadataRecord
{
    u32 type;
    //  unsigned number values
    u64 unsigned_val;
    //  signed number values
    i64 signed_val;
    //  float-based values
    double float_val;
    //  bool-based values
    bool bool_val;
    //  string-based values
    std::string_view string_val;    //  its a view into the buf, not its own data
    //  array-based values
    u32 array_elem_type;
    u64 array_elem_count;
    std::vector<u64> array_unsigned_vals;   //  array values, if array_elem_type is for an unsigned variety
    std::vector<i64> array_signed_vals;   //  array values, if array_elem_type is for a signed variety
    std::vector<double> array_float_vals;   //  array vals if elems are floats/doubles
    std::vector<bool> array_bool_vals;  
    std::vector<std::string_view> array_string_vals;    //  strings stored as stringview to avoid copy
};

class GGUF_File
{
    private:
    std::string path;
    std::span<const u8> buf;
    std::unordered_map<std::string_view, MetadataRecord> metadata_map;
    GGUFFileStatus status  = GGUFFileStatus::NONE;
    u64 cursor = 0; //  the pointer to the position reads start from; 0 = index 0
    int error_code = 0; //  not valid when not in a BAD_* state
    u32 version = 0;
    u32 tensor_count;
    u64 metadata_entry_count;
    void init();

    bool cursor_oob(){return cursor >= buf.size();}
    bool offset_oob(u64 offset) {return offset >= buf.size();}
    bool move_forward(u64 offset)   //  performs cursor + offset (bytes); returns false if this would have been OOB, true on success
    {
        if (offset_oob(cursor+offset)) return false;
        cursor += offset;
        return true;
    }
    bool move_backward(u64 offset) //  performs cursor - offset (bytes); returns false if this would have been OOB, true on success
    {
        if (offset_oob(cursor-offset)) return false;
        cursor -= offset;
        return true;
    }
    bool move_to(u64 addr); //  directly moves cursor to a position; returns false if OOB true on success

    //  these methods try to read from the position of the cursor and throw an OOBException if the address they're about to read is ever OOB
    std::span<const u8> extract_span(u64 byte_count);   //  extracts a range of u8 starting at the cursor
    u64 extract_u64();
    u32 extract_u32();
    u16 extract_u16();
    u8 extract_u8();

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
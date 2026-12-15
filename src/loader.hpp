#pragma once
#include "shared.hpp"
#include <optional>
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

enum class RecordType : u32
{
    UINT8 = 0,
    INT8 = 1,
    UINT16 = 2,
    INT16 = 3,
    UINT32 = 4,
    INT32  = 5,
    FLOAT32 = 6,
    BOOL = 7,
    STRING = 8,
    ARRAY = 9,
    UINT64 = 10,
    INT64 = 11,
    FLOAT64 = 12
};

enum class TensorType: u32
{
    F32 = 0,
    F16 = 1,
    Q4_0 = 2,
    Q4_1 = 3,
    Q5_0 = 6,
    Q5_1 = 7,
    Q8_0 = 8,
    Q8_1 = 9,
    Q2_K = 10,
    Q3_K = 11,
    Q4_K = 12,
    Q5_K = 13,
    Q6_K = 14,
    Q8_K = 15,
    IQ2_XXS = 16,
    IQ2_XS = 17,
    IQ3_XXS = 18,
    IQ1_S = 19,
    IQ4_NL = 20,
    IQ3_S = 21,
    IQ2_S = 22,
    IQ4_XS = 23,
    I8 = 24,
    I16 = 25,
    I32 = 26,
    I64 = 27,
    F64 = 28,
    IQ1_M = 29,
    BF16 = 30
};

constexpr std::string tensortype_to_string(u32 t)
{
    switch (t) {
        case 0:  return "F32";
        case 1:  return "F16";
        case 2:  return "Q4_0";
        case 3:  return "Q4_1";
        case 6:  return "Q5_0";
        case 7:  return "Q5_1";
        case 8:  return "Q8_0";
        case 9:  return "Q8_1";
        case 10: return "Q2_K";
        case 11: return "Q3_K";
        case 12: return "Q4_K";
        case 13: return "Q5_K";
        case 14: return "Q6_K";
        case 15: return "Q8_K";
        case 16: return "IQ2_XXS";
        case 17: return "IQ2_XS";
        case 18: return "IQ3_XXS";
        case 19: return "IQ1_S";
        case 20: return "IQ4_NL";
        case 21: return "IQ3_S";
        case 22: return "IQ2_S";
        case 23: return "IQ4_XS";
        case 24: return "I8";
        case 25: return "I16";
        case 26: return "I32";
        case 27: return "I64";
        case 28: return "F64";
        case 29: return "IQ1_M";
        case 30: return "BF16";
        default: return std::to_string(t);
    }
}



constexpr std::string recordtype_to_string(RecordType t)
{
    switch (t) {
        case RecordType::UINT8:   return "UINT8";
        case RecordType::INT8:    return "INT8";
        case RecordType::UINT16:  return "UINT16";
        case RecordType::INT16:   return "INT16";
        case RecordType::UINT32:  return "UINT32";
        case RecordType::INT32:   return "INT32";
        case RecordType::FLOAT32: return "FLOAT32";
        case RecordType::BOOL:    return "BOOL";
        case RecordType::STRING:  return "STRING";
        case RecordType::ARRAY:   return "ARRAY";
        case RecordType::UINT64:  return "UINT64";
        case RecordType::INT64:   return "INT64";
        case RecordType::FLOAT64: return "FLOAT64";
        default:                  return "UNKNOWN";
    }
}

struct OOBException
{
    u64 addr;
};

struct InitException
{
    std::string error_string;
};

struct Tensor
{
    std::string name;
    u32 n_dimensions;
    std::vector<u64> dims;
    u32 type;
    u64 offset;
    u64 n_bytes;
    std::span<const u8> data;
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
    u64 array_elem_count = 0;
    std::vector<u64> array_unsigned_vals{};   //  array values, if array_elem_type is for an unsigned variety
    std::vector<i64> array_signed_vals{};   //  array values, if array_elem_type is for a signed variety
    std::vector<double> array_float_vals{};   //  array vals if elems are floats/doubles
    std::vector<bool> array_bool_vals{};  
    std::vector<std::string_view> array_string_vals{};    //  strings stored as stringview to avoid copy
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
    u64 tensor_count;
    u64 metadata_entry_count;
    std::unordered_map<std::string,Tensor> tensor_map;

    //  hyper_parameters:
    std::string general_architecture;
    long block_count = 0;
    long embedding_length = 0;
    long feed_forward_length = 0;
    long attention_head_count = 0;
    long attention_head_count_kv = 0;
    long attention_key_length = 0;
    long vocab_size = 0;
    long context_length = 0;
    double rope_freq_base = 0;
    double attention_layer_norm_rms_epsilon;

    //  pulling from metadata:
    std::string_view get_string(std::string_view key) const;
    long get_int(std::string_view key, std::optional<long> def = std::nullopt) const;
    double get_float(std::string_view key, std::optional<double> def = std::nullopt) const;
    long get_array_len(std::string_view key) const;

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

    int extract_hyperparams();    //  Extracts the hyperparameters content (mach: model: llama, layers x, embd x, ...); returns 0 on success 1 on fail


    //----------PUBLIC METHODS ----------//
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
    std::string get_path(){return path;}

    void print_info();   //  prints info, doesn't verify they're correct though, run extract_hyperparams() before calling this
    void print_weights() const;

    //  public methods for accessing metadata depending on what kind of metadata is needed:
    std::optional<std::string_view> try_get_string(std::string_view key) const;
    std::optional<long> try_get_int(std::string_view key) const;
    std::optional<double> try_get_float(std::string_view key) const;
    std::optional<long> try_get_array_len(std::string_view key) const;
    std::optional<bool> try_get_bool(std::string_view key) const;

    //  public methods for getting tensors or tensor data:
    const Tensor* try_get_tensor(std::string key);

    //  for metadata that is an array this suite can be used instead:
    const std::vector<u64>& get_u64_array(std::string_view key) const;
    const std::vector<i64>& get_i64_array(std::string_view key) const;
    const std::vector<double>& get_float_array(std::string_view key) const;
    const std::vector<bool>& get_bool_array(std::string_view key) const;
    const std::vector<std::string_view>& get_string_array(std::string_view key) const;

    long get_vocab_size() {return vocab_size;}
    long get_embd(){ return embedding_length;}
    long get_block_count(){ return block_count;}
    long get_context_length() {return context_length;}
    
    long get_d() {return attention_key_length;}
    long get_hkv() {return attention_head_count_kv;}
    long get_f() {return feed_forward_length;}
    long get_v() {return vocab_size;}
    long get_h() {return attention_head_count;}
    long get_e() {return embedding_length;}
    long get_n() {return block_count;}
    
    double get_rope_freq_base() {return rope_freq_base;}
    double get_rms_epsilon() const { return attention_layer_norm_rms_epsilon;}
};
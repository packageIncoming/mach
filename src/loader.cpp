#include "loader.hpp"
#include <cstring>
#include <fcntl.h>
#include <cstdio>
#include <iostream>
#include <set>
#include <string>
#include <string_view>
#include <sys/stat.h>
#include <unistd.h>
#include <cinttypes>
#include <optional>

void GGUF_File::init()
{
    std::string_view current_key{};
    u64 current_entry = 0;

    //  extract metadata and put into metadata_map
    try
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
        if (fsize <4)
        {
            status = GGUFFileStatus::BAD_SHORT;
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
        u32 magic = extract_u32();
        if (magic != 0x46554747)
        {
            //  invalid magic
            status = GGUFFileStatus::BAD_MAGIC;
            return;
        }
        //  verify version == 3
        move_forward(0x4);
        version = extract_u32();
        if (version != 3)
        {
            //  invalid version
            status = GGUFFileStatus::BAD_VERSION;
            return;
        }
        //  read tensor count
        move_forward(0x4);
        tensor_count = extract_u64();
        //  read metadata entry count
        move_forward(0x8);
        metadata_entry_count = extract_u64();
        move_forward(0x8);
        //  begin reading the metadata entries:
        /*
            +--------------------------+------------+------------------------------+
            | key: a string            | value type | value: its layout depends on |
            | (u64 length, then bytes) |   (u32)    | the value type               |
            +--------------------------+------------+------------------------------+

            value types:
            Id Type The value in the file
            0, 1 UINT8, INT8 1 byte
            2, 3 UINT16, INT16 2 bytes
            4, 5 UINT32, INT32 4 bytes
            6 FLOAT32 4 bytes
            7 BOOL 1 byte: 0 is false, 1 is true
            8 STRING u64 length, then that many bytes
            9 ARRAY u32 element type, u64 element count, then the elements
            10, 11 UINT64, INT64 8 bytes
            12 FLOAT64 8 bytes

            conventions followed from llama.cpp:
                refuse array of arrays
                refuse duplicate keys
            
        */


        for (u64 i = 0; i < metadata_entry_count; ++i)
        {
            current_key = {};
            current_entry = i + 1;
            u64 key_len = extract_u64();
            move_forward(0x8);
            std::span<const u8> str_raw = extract_span(key_len);
            std::string_view key = std::string_view(reinterpret_cast<const char*>(str_raw.data()), str_raw.size());
            current_key = key;
            //  if this key already exists it's an error
            if (metadata_map.find(key) != metadata_map.end())
            {
                throw InitException{"mach: " + path + ": duplicate key '" + std::string(key) + "'\n"};
            }
            //  begin constructing the MetadataRecord
            MetadataRecord record{};

            move_forward(key_len);
            u32 val_type = extract_u32();
            record.type = val_type;
            move_forward(0x4);
            // extract the value
            switch(val_type)
            {
                case 0:
                {
                    // uint8
                    record.unsigned_val = extract_u8();
                    move_forward(1);
                    
                    break;
                }
                case 1:
                {
                    // int8
                    record.signed_val = static_cast<i8>(extract_u8());
                    move_forward(1);
                    break;
                }
                case 2:
                {
                    // uint16
                    record.unsigned_val = extract_u16();
                    move_forward(2);
                    break;
                }
                case 3:
                {
                    // int16
                    record.signed_val = static_cast<i16>(extract_u16());
                    move_forward(2);
                    break;
                }
                case 4:
                {
                    //  u32
                    record.unsigned_val = extract_u32();
                    move_forward(4);
                    break;
                }
                case 5:
                {
                    //  i32
                    record.signed_val = static_cast<i32>(extract_u32());
                    move_forward(4);
                    break;
                }
                case 6:
                {
                    //  float32
                    record.float_val = std::bit_cast<float>(extract_u32());
                    move_forward(4);
                    break;
                }
                case 7:
                {
                    //  bool
                    record.bool_val = static_cast<bool>(extract_u8());
                    move_forward(1);
                    break;
                }
                case 8:
                {
                    //  string
                    //  get u64 length
                    u64 len = extract_u64();
                    move_forward(8);
                    //  consume that many bytes
                    std::span<const u8> strbytes = extract_span(len);
                    //  make the string_view obj
                    record.string_val = std::string_view(reinterpret_cast<const char*>(strbytes.data()),strbytes.size());
                    move_forward(len);
                    break;
                }
                case 9:
                {
                    //  array
                    //  get u32 element type
                    u32 elem_type = extract_u32();
                    move_forward(4);
                    //  if the element type is also an array (arr of arrs) throw and stop
                    if (elem_type == 9)
                    {
                        throw InitException("mach: nested array not supported in GGUF file\n");
                    }
                    //  get u64 element count
                    u64 elem_count = extract_u64();
                    record.array_elem_count = elem_count;
                    record.array_elem_type = elem_type;
                    move_forward(8);
                    //  consume elements
                    for(u64 e_idx = 0; e_idx< elem_count; ++e_idx)
                    {
                        switch(elem_type)
                        {
                            case 0:
                            {
                                // uint8
                                record.array_unsigned_vals.push_back(extract_u8());
                                move_forward(1);
                                break;
                            }
                            case 1:
                            {
                                // int8
                                record.array_signed_vals.push_back(static_cast<i8>(extract_u8()));
                                move_forward(1);
                                break;
                            }
                            case 2:
                            {
                                // uint16
                                record.array_unsigned_vals.push_back(extract_u16());
                                move_forward(2);
                                break;
                            }
                            case 3:
                            {
                                // int16
                                record.array_signed_vals.push_back(static_cast<i16>(extract_u16()));
                                move_forward(2);
                                break;
                            }
                            case 4:
                            {
                                //  u32
                                record.array_unsigned_vals.push_back(extract_u32());
                                move_forward(4);
                                break;
                            }
                            case 5:
                            {
                                //  i32
                                record.array_signed_vals.push_back(static_cast<i32>(extract_u32()));
                                move_forward(4);
                                break;
                            }
                            case 6:
                            {
                                //  float32
                                record.array_float_vals.push_back(std::bit_cast<float>(extract_u32()));
                                move_forward(4);
                                break;
                            }
                            case 7:
                            {
                                //  bool
                                record.array_bool_vals.push_back(static_cast<bool>(extract_u8()));
                                move_forward(1);
                                break;
                            }
                            case 8:
                            {
                                //  string
                                //  get u64 length
                                u64 _len = extract_u64();
                                move_forward(8);
                                //  consume that many bytes
                                std::span<const u8> _strbytes = extract_span(_len);
                                //  make the string_view obj
                                record.array_string_vals.push_back(std::string_view(reinterpret_cast<const char*>(_strbytes.data()),_strbytes.size()));
                                move_forward(_len);
                                break;
                            }
                            case 10:
                            {
                                //  u64
                                record.array_unsigned_vals.push_back(extract_u64());
                                move_forward(8);
                                break;
                            }
                            case 11:
                            {
                                //  i64
                                record.array_signed_vals.push_back(static_cast<i64>(extract_u64()));
                                move_forward(8);
                                break;
                            }
                            case 12:
                            {
                                //  float64
                                record.array_float_vals.push_back(std::bit_cast<double>(extract_u64()));
                                move_forward(8);
                                break;
                            }
                            default:
                                throw InitException("mach: unknown type\n");
                        }
                    }
                    break;
                }
                case 10:
                {
                    //  u64
                    record.unsigned_val = extract_u64();
                    move_forward(8);
                    break;
                }
                case 11:
                {
                    //  i64
                    record.signed_val = static_cast<i64>(extract_u64());
                    move_forward(8);
                    break;
                }
                case 12:
                {
                    //  float64
                    record.float_val = std::bit_cast<double>(extract_u64());
                    move_forward(8);
                    break;
                }
                default:
                    throw InitException("mach: unknown type\n");
            }
            //  add to the hashmap
            metadata_map[key] = record;
        }

    }
    catch (OOBException& e)
    {
        if (!current_key.empty())
            std::cerr << "mach: " << path << ": file ends inside metadata (key '" << current_key << "')\n";
        else
            std::cerr << "mach: " << path << ": file ends inside metadata (entry " << current_entry << " of " << metadata_entry_count << ")\n";
        status = GGUFFileStatus::BAD_UNKNOWN;
        return;
    }
    catch (InitException& e)
    {
        std::cerr << e.error_string;
        status = GGUFFileStatus::BAD_UNKNOWN;
        return;
    }

    //  now the metadata map should be filled, try extracting and setting hyperparams
    if (extract_hyperparams())
    {
        //  failed
        status = GGUFFileStatus::BAD_UNKNOWN;
        return;
    }

    print_info();

    //  now extract tensor headers and their data
    std::string_view current_tensor{};
    try {
        constexpr u64 U64_MAX = std::numeric_limits<u64>::max();

        for (u32 i = 0; i < tensor_count; ++i)
        {
            current_tensor = {};
            Tensor t{};

            //  get name len
            u64 name_len = extract_u64();
            move_forward(8);

            //  get name
            std::span<const u8> str_raw = extract_span(name_len);
            move_forward(name_len);
            std::string_view name_view(reinterpret_cast<const char*>(str_raw.data()), str_raw.size());
            t.name = name_view;
            current_tensor = name_view;

            //  get n_dims
            t.n_dimensions = extract_u32();
            move_forward(4);
            if (t.n_dimensions < 1 || t.n_dimensions > 4)
            {
                throw InitException{
                    "mach: " + path + ": tensor '" + std::string(t.name) + "' has " +
                    std::to_string(t.n_dimensions) + " dimensions (1 to 4 allowed)\n"
                };
            }

            //  get dims and check element count overflow
            u64 n_elements = 1;
            for (u32 dim_i = 0; dim_i < t.n_dimensions; ++dim_i)
            {
                u64 dim = extract_u64();
                move_forward(8);
                if (dim != 0 && n_elements > U64_MAX / dim)
                {
                    throw InitException{
                        "mach: " + path + ": tensor '" + std::string(t.name) + "' is too large\n"
                    };
                }
                n_elements *= dim;
                t.dims.push_back(dim);
            }

            //  get type
            t.type = extract_u32();
            move_forward(4);

            if (t.type == static_cast<u32>(TensorType::F32))
            {
                //  check element_count * 4 (F32 byte size) overflow
                if (n_elements > U64_MAX / 4)
                {
                    throw InitException{
                        "mach: " + path + ": tensor '" + std::string(t.name) + "' is too large\n"
                    };
                }
                t.n_bytes = n_elements * 4;
            
            }
            else if (t.type == static_cast<u32>(TensorType::Q8_0))
            {
                if (t.dims[0] % 32 != 0) {
                    throw InitException{
                        "mach: " + path + ": tensor '" + std::string(t.name) +
                        "' has type Q8_0 but rows of " + std::to_string(t.dims[0]) +
                        " values (not a multiple of 32)\n"
                    };
                }
                if (n_elements / 32 > U64_MAX / 34)
                {
                    //  this is going to overflow
                    throw InitException{
                        "mach: " + path + ": tensor '" + std::string(t.name) + "' is too large\n"
                    };
                }
                //  A Q8_0 model has weights in blocks of 32, and each block also has a 2-byte F16 scale factor that we 
                //  need to include. 
                t.n_bytes = n_elements/ 32 * 34;
            }
            else
            {
                //  unsupported tensor type
                throw InitException{
                    "mach: " + path + ": tensor '" + std::string(t.name) +
                    "' has unsupported type " + tensortype_to_string(t.type) + "\n"
                };
            }

            //  get offset
            t.offset = extract_u64();
            move_forward(8);
            //  add to the tensor_map
            tensor_map[t.name] = t;
        }

        //  now assign each tensor its span within buf
        long a = get_int("general.alignment", 32);
        if (a < 8 || (a & (a - 1)) != 0)
        {
            throw InitException{
                "mach: " + path + ": invalid alignment " + std::to_string(a) +
                " (key 'general.alignment' must be a power of two, at least 8)\n"
            };
        }
        u64 alignment = static_cast<u64>(a);
        u64 pad = (alignment - (cursor % alignment)) % alignment;
        u64 tensor_data_offset = cursor + pad; // the starting position where the data begins
        for (auto& [k,t] : tensor_map)
        {
            if (t.offset > buf.size() ||
                tensor_data_offset > buf.size() - t.offset ||
                t.n_bytes > buf.size() - (tensor_data_offset + t.offset))
            {
                throw InitException{"mach: " + path + ": tensor '" + std::string(t.name) + "' runs past the end of the file\n"};
            }
            t.data = buf.subspan(tensor_data_offset + t.offset, t.n_bytes);
        }

        //  now to verify each layer has its requisite tensors
        //  2 tensors for the whole mode
        //  9 per layer blk.N. ...
        /*
            Tensor Shape, in file order SmolLM2-135M
            token_embd.weight [E, V] [576, 49152]
            output_norm.weight [E] [576]
            blk.N.attn_norm.weight [E] [576]
            blk.N.attn_q.weight [E, H × D] [576, 576]
            blk.N.attn_k.weight [E, K × D] [576, 192]
            blk.N.attn_v.weight [E, K × D] [576, 192]
            blk.N.attn_output.weight [H × D, E] [576, 576]
            blk.N.ffn_norm.weight [E] [576]
            blk.N.ffn_gate.weight [E, F] [576, 1536]
            blk.N.ffn_up.weight [E, F] [576, 1536]
            blk.N.ffn_down.weight [F, E] [1536, 576]

            E = embd 
            K = kv heads
            D = head dim
            F = ff
            V = vocab
            Dimensions are in file order

        */

        auto format_shape = [](std::span<const u64> dims) -> std::string {
            std::string s = "[";
            for (size_t i = 0; i < dims.size(); ++i) {
                if (i > 0) s += ", ";
                s += std::to_string(dims[i]);
            }
            s += "]";
            return s;
        };

        auto require_tensor = [&](std::string name, std::initializer_list<u64> expected) -> const Tensor& {
            auto it = tensor_map.find(name);
            if (it == tensor_map.end()) {
                throw InitException{"mach: " + path + ": missing tensor '" + name + "'\n"};
            }
            const Tensor& t = it->second;
            std::vector<u64> actual = t.dims;
            while (actual.size() > 1 && actual.back() == 1) {
                actual.pop_back();
            }
            std::vector<u64> exp_vec(expected);
            if (actual != exp_vec) {
                throw InitException{
                    "mach: " + path + ": tensor '" + name + "' has shape " +
                    format_shape(t.dims) + ", expected " + format_shape(exp_vec) + "\n"
                };
            }
            return t;
        };

        const u64 E = static_cast<u64>(embedding_length);
        const u64 H = static_cast<u64>(attention_head_count);
        const u64 K = static_cast<u64>(attention_head_count_kv);
        const u64 D = static_cast<u64>(attention_key_length);
        const u64 F = static_cast<u64>(feed_forward_length);
        const u64 V = static_cast<u64>(vocab_size);

        //  2 model-level tensors
        require_tensor("token_embd.weight",  {E, V});
        require_tensor("output_norm.weight", {E});

        //  9 tensors per layer
        for (long n = 0; n < block_count; ++n) {
            const std::string blk = "blk." + std::to_string(n) + ".";
            require_tensor(blk + "attn_norm.weight",   {E});
            require_tensor(blk + "attn_q.weight",      {E, H * D});
            require_tensor(blk + "attn_k.weight",      {E, K * D});
            require_tensor(blk + "attn_v.weight",      {E, K * D});
            require_tensor(blk + "attn_output.weight", {H * D, E});
            require_tensor(blk + "ffn_norm.weight",    {E});
            require_tensor(blk + "ffn_gate.weight",    {E, F});
            require_tensor(blk + "ffn_up.weight",      {E, F});
            require_tensor(blk + "ffn_down.weight",    {F, E});
        }


    }
    catch (OOBException& e)
    {
        if (!current_tensor.empty())
            std::cerr << "mach: " << path << ": file ends inside the tensor table (tensor '" << current_tensor << "')\n";
        else
            std::cerr << "mach: " << path << ": file ends inside the tensor table\n";
        status = GGUFFileStatus::BAD_UNKNOWN;
        return;
    }
    catch (InitException& e)
    {
        std::cerr << e.error_string;
        status = GGUFFileStatus::BAD_UNKNOWN;
        return;
    }


    //  all is done, set status to VALID
    status = GGUFFileStatus::VALID;
}

int GGUF_File::extract_hyperparams()
{
    //  verify the ten hyperparameters and set defaults for the non-critical ones
    /*
        block_count embedding_length feed_forward_length attention.head_count
            attention.head_count_kv attention.key_length vocab_size context_length
            rope.freq_base attention.layer_norm_rms_epsilon

        critical rows get print to stderr "missing key '<key>'"

        kv heads must cleanly divide heads

        rope base eps get printed with six sig digits no trailing zeroes and exponent when # is very small or alrge
        
    */
    try
    {

        general_architecture = get_string("general.architecture");
        if (general_architecture != "llama")
        {
            throw InitException{"mach: " + path + ": unsupported architecture '" + general_architecture + "' (only 'llama' is supported)\n"};
        }
        const std::string prefix = general_architecture + ".";

        block_count                      = get_int(prefix + "block_count");
        embedding_length                 = get_int(prefix + "embedding_length");
        feed_forward_length              = get_int(prefix + "feed_forward_length");
        attention_head_count             = get_int(prefix + "attention.head_count");
        attention_head_count_kv          = get_int(prefix + "attention.head_count_kv", attention_head_count);
        attention_key_length             = get_int(prefix + "attention.key_length", embedding_length / attention_head_count);
        context_length                   = get_int(prefix + "context_length");
        rope_freq_base                   = get_float(prefix + "rope.freq_base", 10000.0);
        attention_layer_norm_rms_epsilon = get_float(prefix + "attention.layer_norm_rms_epsilon");
        
        if (attention_head_count_kv <= 0 || attention_head_count % attention_head_count_kv != 0) {
            throw InitException{
                "mach: " + path + ": key '" + prefix + "attention.head_count_kv' (" +
                std::to_string(attention_head_count_kv) + ") does not divide the head count (" +
                std::to_string(attention_head_count) + ")\n"
            };
        }

        if (metadata_map.contains(prefix + "vocab_size")) {
            vocab_size = get_int(prefix + "vocab_size");
        } else {
            vocab_size = get_array_len("tokenizer.ggml.tokens");
        }

    }
    catch (InitException& e)
    {
        status = GGUFFileStatus::BAD_UNKNOWN;
        std::cerr << e.error_string;
        return 1;
    }

    return 0;
}

void GGUF_File::print_info()
{
    std::fprintf(stderr, "mach: gguf: version %" PRIu32 ", %" PRIu64 " tensors, %" PRIu64 " keys\n",
                 version, tensor_count, metadata_entry_count);

    std::fprintf(stderr, "mach: model: %s, layers %ld, embd %ld, ff %ld, heads %ld, kv heads %ld, head dim %ld\n",
                 general_architecture.c_str(),
                 block_count,
                 embedding_length,
                 feed_forward_length,
                 attention_head_count,
                 attention_head_count_kv,
                 attention_key_length);

    std::fprintf(stderr, "mach: model: vocab %ld, ctx %ld, rope base %g, eps %g\n",
                 vocab_size,
                 context_length,
                 rope_freq_base,
                 attention_layer_norm_rms_epsilon);
}
void GGUF_File::print_weights() const
{
    std::set<u32> types_present;
    u64 total_params = 0;
    u64 total_bytes = 0;

    for (const auto& [name, t] : tensor_map)
    {
        types_present.insert(t.type);

        u64 elems = 1;
        for (u64 d : t.dims)
        {
            elems *= d;
        }
        total_params += elems;
        total_bytes += t.n_bytes;
    }

    std::string types_str;
    for (u32 type_id : types_present)
    {
        if (!types_str.empty()) types_str += "+";
        types_str += tensortype_to_string(type_id);
    }

    double mib = static_cast<double>(total_bytes) / (1024.0 * 1024.0);
    std::fprintf(stderr, "mach: weights: %s, %" PRIu64 " parameters, %.1f MiB\n",
                 types_str.c_str(), total_params, mib);
}

//  getting metadata whose value is an array
const std::vector<u64>& GGUF_File::get_u64_array(std::string_view key) const
{
    static const std::vector<u64> empty{};
    auto it = metadata_map.find(key);
    if (it == metadata_map.end()) return empty;

    auto type = static_cast<RecordType>(it->second.type);
    if (type != RecordType::ARRAY) {
        throw InitException{"mach: " + path + ": key '" + std::string(key) + "' has type " + recordtype_to_string(type) + ", expected an array\n"};
    }
    auto elem_type = static_cast<RecordType>(it->second.array_elem_type);
    switch (elem_type) {
        case RecordType::UINT8:
        case RecordType::UINT16:
        case RecordType::UINT32:
        case RecordType::UINT64:
            return it->second.array_unsigned_vals;
        default:
            throw InitException{"mach: " + path + ": key '" + std::string(key) + "' has element type " + recordtype_to_string(elem_type) + ", expected an unsigned integer\n"};
    }
}

const std::vector<i64>& GGUF_File::get_i64_array(std::string_view key) const
{
    static const std::vector<i64> empty{};
    auto it = metadata_map.find(key);
    if (it == metadata_map.end()) return empty;

    auto type = static_cast<RecordType>(it->second.type);
    if (type != RecordType::ARRAY) {
        throw InitException{"mach: " + path + ": key '" + std::string(key) + "' has type " + recordtype_to_string(type) + ", expected an array\n"};
    }
    auto elem_type = static_cast<RecordType>(it->second.array_elem_type);
    switch (elem_type) {
        case RecordType::INT8:
        case RecordType::INT16:
        case RecordType::INT32:
        case RecordType::INT64:
            return it->second.array_signed_vals;
        default:
            throw InitException{"mach: " + path + ": key '" + std::string(key) + "' has element type " + recordtype_to_string(elem_type) + ", expected a signed integer\n"};
    }
}

const std::vector<double>& GGUF_File::get_float_array(std::string_view key) const
{
    static const std::vector<double> empty{};
    auto it = metadata_map.find(key);
    if (it == metadata_map.end()) return empty;

    auto type = static_cast<RecordType>(it->second.type);
    if (type != RecordType::ARRAY) {
        throw InitException{"mach: " + path + ": key '" + std::string(key) + "' has type " + recordtype_to_string(type) + ", expected an array\n"};
    }
    auto elem_type = static_cast<RecordType>(it->second.array_elem_type);
    if (elem_type != RecordType::FLOAT32 && elem_type != RecordType::FLOAT64) {
        throw InitException{"mach: " + path + ": key '" + std::string(key) + "' has element type " + recordtype_to_string(elem_type) + ", expected a float\n"};
    }
    return it->second.array_float_vals;
}

const std::vector<bool>& GGUF_File::get_bool_array(std::string_view key) const
{
    static const std::vector<bool> empty{};
    auto it = metadata_map.find(key);
    if (it == metadata_map.end()) return empty;

    auto type = static_cast<RecordType>(it->second.type);
    if (type != RecordType::ARRAY) {
        throw InitException{"mach: " + path + ": key '" + std::string(key) + "' has type " + recordtype_to_string(type) + ", expected an array\n"};
    }
    auto elem_type = static_cast<RecordType>(it->second.array_elem_type);
    if (elem_type != RecordType::BOOL) {
        throw InitException{"mach: " + path + ": key '" + std::string(key) + "' has element type " + recordtype_to_string(elem_type) + ", expected a bool\n"};
    }
    return it->second.array_bool_vals;
}

const std::vector<std::string_view>& GGUF_File::get_string_array(std::string_view key) const
{
    static const std::vector<std::string_view> empty{};
    auto it = metadata_map.find(key);
    if (it == metadata_map.end()) return empty;

    auto type = static_cast<RecordType>(it->second.type);
    if (type != RecordType::ARRAY) {
        throw InitException{"mach: " + path + ": key '" + std::string(key) + "' has type " + recordtype_to_string(type) + ", expected an array\n"};
    }
    auto elem_type = static_cast<RecordType>(it->second.array_elem_type);
    if (elem_type != RecordType::STRING) {
        throw InitException{"mach: " + path + ": key '" + std::string(key) + "' has element type " + recordtype_to_string(elem_type) + ", expected a string\n"};
    }
    return it->second.array_string_vals;
}

//  public helpers for getting tensors
const Tensor* GGUF_File::try_get_tensor(std::string key) 
{
    auto it = tensor_map.find(key);
    if (it == tensor_map.end()) return nullptr;

    return &it->second;
}

//  public helpers for getting metadata
std::optional<std::string_view> GGUF_File::try_get_string(std::string_view key) const
{
    auto it = metadata_map.find(key);
    if (it == metadata_map.end()) return std::nullopt;

    auto type = static_cast<RecordType>(it->second.type);
    if (type != RecordType::STRING) {
        throw InitException{"mach: " + path + ": key '" + std::string(key) + "' has type " + recordtype_to_string(type) + ", expected a string\n"};
    }
    return it->second.string_val;
}

std::optional<long> GGUF_File::try_get_int(std::string_view key) const
{
    auto it = metadata_map.find(key);
    if (it == metadata_map.end()) return std::nullopt;

    auto type = static_cast<RecordType>(it->second.type);
    switch (type) {
        case RecordType::UINT8:
        case RecordType::UINT16:
        case RecordType::UINT32:
        case RecordType::UINT64:
            return static_cast<long>(it->second.unsigned_val);
        case RecordType::INT8:
        case RecordType::INT16:
        case RecordType::INT32:
        case RecordType::INT64:
            return static_cast<long>(it->second.signed_val);
        default:
            throw InitException{"mach: " + path + ": key '" + std::string(key) + "' has type " + recordtype_to_string(type) + ", expected an integer\n"};
    }
}

std::optional<double> GGUF_File::try_get_float(std::string_view key) const
{
    auto it = metadata_map.find(key);
    if (it == metadata_map.end()) return std::nullopt;

    auto type = static_cast<RecordType>(it->second.type);
    switch (type) {
        case RecordType::FLOAT32:
        case RecordType::FLOAT64:
            return it->second.float_val;
        default:
            throw InitException{"mach: " + path + ": key '" + std::string(key) + "' has type " + recordtype_to_string(type) + ", expected a float\n"};
    }
}

std::optional<bool> GGUF_File::try_get_bool(std::string_view key) const
{
    auto it = metadata_map.find(key);
    if (it == metadata_map.end()) return std::nullopt;

    auto type = static_cast<RecordType>(it->second.type);
    if (type != RecordType::BOOL) {
        throw InitException{"mach: " + path + ": key '" + std::string(key) + "' has type " + recordtype_to_string(type) + ", expected a bool\n"};
    }
    return it->second.bool_val;
}

std::optional<long> GGUF_File::try_get_array_len(std::string_view key) const
{
    auto it = metadata_map.find(key);
    if (it == metadata_map.end()) return std::nullopt;

    auto type = static_cast<RecordType>(it->second.type);
    if (type != RecordType::ARRAY) {
        throw InitException{"mach: " + path + ": key '" + std::string(key) + "' has type " + recordtype_to_string(type) + ", expected an array\n"};
    }
    return static_cast<long>(it->second.array_elem_count);
}

//  helpers for getting data from metadata records
std::string_view GGUF_File::get_string(std::string_view key) const
{
    auto it = metadata_map.find(key);
    if (it == metadata_map.end()) {
        throw InitException{"mach: " + path + ": missing key '" + std::string(key) + "'\n"};
    }
    auto type = static_cast<RecordType>(it->second.type);
    if (type != RecordType::STRING) {
        throw InitException{"mach: " + path + ": key '" + std::string(key) + "' has type " + recordtype_to_string(type) + ", expected a string\n"};
    }
    return it->second.string_val;
}

long GGUF_File::get_int(std::string_view key, std::optional<long> def) const
{
    auto it = metadata_map.find(key);
    if (it == metadata_map.end()) {
        if (def) return *def;
        throw InitException{"mach: " + path + ": missing key '" + std::string(key) + "'\n"};
    }
    auto type = static_cast<RecordType>(it->second.type);
    switch (type) {
        case RecordType::UINT8:
        case RecordType::UINT16:
        case RecordType::UINT32:
        case RecordType::UINT64:
            return static_cast<long>(it->second.unsigned_val);
        case RecordType::INT8:
        case RecordType::INT16:
        case RecordType::INT32:
        case RecordType::INT64:
            return static_cast<long>(it->second.signed_val);
        default:
            throw InitException{"mach: " + path + ": key '" + std::string(key) + "' has type " + recordtype_to_string(type) + ", expected an integer\n"};
    }
}

double GGUF_File::get_float(std::string_view key, std::optional<double> def) const
{
    auto it = metadata_map.find(key);
    if (it == metadata_map.end()) {
        if (def) return *def;
        throw InitException{"mach: " + path + ": missing key '" + std::string(key) + "'\n"};
    }
    auto type = static_cast<RecordType>(it->second.type);
    switch (type) {
        case RecordType::FLOAT32:
        case RecordType::FLOAT64:
            return it->second.float_val;
        default:
            throw InitException{"mach: " + path + ": key '" + std::string(key) + "' has type " + recordtype_to_string(type) + ", expected a float\n"};
    }
}

long GGUF_File::get_array_len(std::string_view key) const
{
    auto it = metadata_map.find(key);
    if (it == metadata_map.end()) {
        throw InitException{"mach: " + path + ": missing key '" + std::string(key) + "'\n"};
    }
    auto type = static_cast<RecordType>(it->second.type);
    if (type != RecordType::ARRAY) {
        throw InitException{"mach: " + path + ": key '" + std::string(key) + "' has type " + recordtype_to_string(type) + ", expected an array\n"};
    }
    return static_cast<long>(it->second.array_elem_count);
}

//  Extraction methods below:

std::span<const u8> GGUF_File::extract_span(u64 byte_count)
{
    if (cursor > buf.size() || byte_count > buf.size() - cursor)
    {
        throw OOBException{buf.size()};
    }
    return buf.subspan(cursor, byte_count);
}

u64 GGUF_File::extract_u64()
{
    u64 out = 0;
    for(u64 i = 0; i < 8; ++i)
    {
        if (offset_oob(cursor + i)) throw OOBException{cursor+i};
        out |= static_cast<u64>(buf[cursor+i]) << (i * 8);
    }
    return out;
}

u32 GGUF_File::extract_u32()
{
    u64 out = 0;
    for(u64 i = 0; i < 4; ++i)
    {
        if (offset_oob(cursor + i)) throw OOBException{cursor+i};
        out |= static_cast<u64>(buf[cursor+i]) << (i * 8);
    }
    return out;
}

u16 GGUF_File::extract_u16()
{
    u64 out = 0;
    for(u64 i = 0; i < 2; ++i)
    {
        if (offset_oob(cursor + i)) throw OOBException{cursor+i};
        out |= static_cast<u64>(buf[cursor+i]) << (i * 8);
    }
    return out;
}

u8 GGUF_File::extract_u8( )
{
    u64 out = 0;
    for(u64 i = 0; i < 1; ++i)
    {
        if (offset_oob(cursor + i)) throw OOBException{cursor+i};
        out |= static_cast<u64>(buf[cursor+i]) << (i * 8);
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
        case GGUFFileStatus::BAD_SHORT:
            std::cerr << "mach: " << path << ": not a GGUF file (too short)\n";
            break;
        case GGUFFileStatus::BAD_TRUNC_HEADER:
            std::cerr << "mach: " << path << ": file ends inside the header\n";
            break;
        case GGUFFileStatus::BAD_UNKNOWN:
            break;
        case GGUFFileStatus::BAD_REG_FILE:
            std::cerr <<  "mach: " << path << ": cannot open: not a regular file\n";
            break;
        default:
            break;
    }
}
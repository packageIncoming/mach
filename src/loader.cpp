
#include "loader.hpp"
#include <cstring>
#include <fcntl.h>
#include <cstdio>
#include <iostream>
#include <string_view>
#include <sys/stat.h>
#include <unistd.h>

void GGUF_File::init()
{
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

        for(u64 i =0; i < metadata_entry_count; ++i)
        {
            u64 key_len = extract_u64();
            move_forward(0x8);
            std::span<const u8> str_raw = extract_span(key_len);
            //  cast it to a string_view
            std::string_view key = std::string_view(reinterpret_cast<const char*>(str_raw.data()),str_raw.size());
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
                        status = GGUFFileStatus::BAD_UNKNOWN;
                        std::cerr<< "mach: nested array not supported in GGUF file\n";
                        return;
                    }
                    //  get u64 element count
                    u64 elem_count = extract_u64();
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
                                std::cerr<<"unknown type\n";
                                status = GGUFFileStatus::BAD_UNKNOWN;
                                return;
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
                    std::cerr << "unknown type\n";
                    status = GGUFFileStatus::BAD_UNKNOWN;
                    return; 
            }
            //  add to the hashmap
            metadata_map[key] = record;
        }


        //  all is done, set status to VALID
        status = GGUFFileStatus::VALID;
    }
    catch (OOBException)
    {
        status = GGUFFileStatus::BAD_SHORT;
        return;
    }
}

std::span<const u8> GGUF_File::extract_span(u64 byte_count)
{
    if (offset_oob(cursor+byte_count-1)) 
    {
        throw OOBException{std::min(buf.size(),cursor+byte_count-1)};
    }
    return buf.subspan(cursor,byte_count);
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
// tokenizer.h: turns text into token ids, and token ids back into bytes.
//
// WHAT THIS IS
//   A language model does not read letters. It reads whole numbers called token ids. Each
//   id stands for one entry of a fixed list, the vocabulary: a word with its leading space
//   (" the"), a piece of a word, a single byte, or a special marker such as <|endoftext|>.
//   This header converts between text and ids:
//       encode("Hello world")  ->  {19556, 905}        (the ids SmolLM2-135M uses)
//       decode(905)            ->  " world"
//   For the models it supports it gives exactly the ids llama.cpp gives for the same text,
//   so an engine using it sees the same input as llama.cpp does. You may treat this file
//   as a black box; nothing below this comment needs to be read in order to use it.
//
// HOW IT WORKS, IN THREE STEPS (only for the curious)
//   1. Special tokens. Any place where the text spells a special token, for example
//      "<|im_start|>", is cut out and becomes that token's id directly.
//   2. Pre-tokenizing. The rest is cut into words by fixed rules: letters stay together, a
//      space sticks to the word after it, digits are kept apart or in small groups, and so
//      on. The rules differ between models; tokenizer.ggml.pre names the set to use.
//   3. Byte-pair encoding (BPE). Each word is written as bytes, one symbol per byte. Then
//      neighbouring symbols are glued together, always taking the pair that comes earliest
//      in the merge list, until no listed pair is left. Each remaining symbol is one token.
//
// BUILDING ONE FROM A GGUF FILE
//   Your loader reads these metadata keys and fills in a tokenizer::Vocab:
//
//     Vocab field  GGUF key                   GGUF type        what to put in it
//     model        tokenizer.ggml.model       string           must be "gpt2"
//     pre          tokenizer.ggml.pre         string           "smollm", "llama-bpe" or "default"
//                                                              ("" if the key is absent: same as "default")
//     tokens       tokenizer.ggml.tokens      array of string  one entry per token id, in order
//     merges       tokenizer.ggml.merges      array of string  in file order
//     token_type   tokenizer.ggml.token_type  array of int32   one per token (leave empty if absent)
//
//   tokenizer.ggml.model, .tokens and .merges are required: llama.cpp refuses a gpt2 file
//   without them, so your loader should too (an empty merges array is allowed).
//   The string_views may point straight into the memory-mapped file. The Tokenizer copies
//   everything it needs, so the Vocab and the mapping may go away once it is constructed.
//   Construction takes a few tens of milliseconds for a 128,000-token vocabulary.
//
// USAGE
//   #include "tokenizer.h"
//
//   tokenizer::Vocab v;
//   v.model = "gpt2";                                   // all five fields come from the GGUF
//   v.pre = "smollm";                                   // metadata, as in the table above
//   v.tokens = ...;  v.merges = ...;  v.token_type = ...;
//   tokenizer::Tokenizer tok(v);                        // throws std::runtime_error if unsupported
//   std::vector<std::int32_t> ids = tok.encode("The capital of France is");
//   std::string again;
//   for (std::int32_t id : ids) again += tok.decode(id); // again == "The capital of France is"
//
// WHAT encode() AND decode() DO, EXACTLY
//   encode(text) returns the ids that llama.cpp's llama_tokenize() returns with
//   add_special = false and parse_special = true, which is what `llama-tokenize --no-bos`
//   prints.
//     - It never adds a begin-of-sequence token. Whether one goes in front is the model's
//       choice (tokenizer.ggml.add_bos_token, tokenizer.ggml.bos_token_id) and your job.
//     - Text that spells a special token (type 2, 3 or 4) always becomes that token.
//     - Bytes that are not valid UTF-8 are first replaced by U+FFFD, encoded as the three
//       bytes EF BF BD, as llama.cpp does. So decoding does not give back invalid bytes.
//     - The empty string gives no ids.
//   decode(id) returns the bytes that llama.cpp's llama-completion prints for that token:
//     - normal tokens (type 1): their bytes. A token can hold part of a character that
//       takes several UTF-8 bytes; print the bytes as they come and the terminal will join
//       them with the next token's bytes.
//     - control tokens (type 3, such as <|endoftext|>) and unknown tokens (type 2): nothing.
//     - user-defined tokens (type 4): their text exactly as the vocabulary spells it.
//     - byte tokens (type 6, spelled <0xHH>): that one byte.
//     - unused (type 5) and undefined (type 0) tokens: nothing.
//     The returned view stays valid as long as the Tokenizer lives.
//   Both functions are const and may be called from several threads at once.
//
// WHAT IS NOT HANDLED
//   Refused with a std::runtime_error whose message names the unsupported value:
//     - tokenizer.ggml.model other than "gpt2" (SentencePiece "llama", WordPiece "bert", ...).
//     - tokenizer.ggml.pre other than "smollm", "llama-bpe", "default"; llama.cpp knows
//       many more, each with its own word-cutting rules.
//     - vocabularies llama.cpp also refuses: two tokens with the same text, a token_type
//       array shorter than the token list, a byte token (type 6) not spelled <0xHH>.
//     - decode() of an id outside the vocabulary.
//   Not done here, by design:
//     - chat templates (tokenizer.chat_template); begin/end-of-sequence policy; deciding
//       which ids end generation. Those belong to the engine.
//   Not reproduced (llama.cpp does these only for other model families, or for files whose
//   token_type does not already mark the tokens involved; the supported models are fine):
//     - llama.cpp changes the type of some tokens because of their name or general.name:
//       for gpt-oss, Gemma, PLaMo, Phi-3 and BERT-style models, and for fill-in-the-middle
//       tokens such as <|fim_prefix|> or <reponame> when the file has no
//       tokenizer.ggml.fim_*_token_id keys. Here such a token keeps the type that
//       token_type gives it. The one name rule that matters for gpt2 vocabularies is
//       reproduced: a token spelled like an end-of-generation marker (<|endoftext|>,
//       <|im_end|>, <|eot_id|>, <|end_of_text|>, ...) counts as a control token whatever
//       its type says.

#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <iterator>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace tokenizer {

// The tokenizer arrays from the GGUF metadata (see the table at the top of this file).
struct Vocab {
    std::string model;                      // tokenizer.ggml.model: must be "gpt2"
    std::string pre;                        // tokenizer.ggml.pre: "smollm", "llama-bpe" or "default"
    std::vector<std::string_view> tokens;   // tokenizer.ggml.tokens
    std::vector<std::string_view> merges;   // tokenizer.ggml.merges
    std::vector<std::int32_t> token_type;   // tokenizer.ggml.token_type (may be empty)
};

namespace detail {

// Strings stored back to back and found by their text (used for the tokens and the merges).
class StringTable {
public:
    void reserve(std::size_t count, std::size_t bytes);
    void add(std::string_view s);                       // appends string number size()
    std::int32_t size() const { return static_cast<std::int32_t>(begin_.size() - 1); }
    std::string_view operator[](std::int32_t i) const;
    void start_index();                                 // call once all strings are added
    std::int32_t insert(std::int32_t i);                // makes string i findable; returns an
                                                        // equal string already findable, or -1
    std::int32_t find(std::string_view a, std::string_view b = {}, std::string_view c = {}) const;

private:
    std::size_t probe(std::string_view a, std::string_view b, std::string_view c, std::uint64_t hash) const;
    std::string text_;
    std::vector<std::uint32_t> begin_{0};  // string i is text_[begin_[i], begin_[i + 1])
    std::vector<std::uint64_t> slots_;     // hash index: (upper half of hash) << 32 | i, or ~0
};

}  // namespace detail

class Tokenizer {
public:
    // Throws std::runtime_error if the vocabulary is not supported.
    explicit Tokenizer(const Vocab& vocab);

    // Text to token ids. Adds no begin-of-sequence token; special-token text is recognised.
    std::vector<std::int32_t> encode(std::string_view text) const;

    // The bytes of one token as llama-completion prints them (may be part of a UTF-8
    // character; empty for control tokens). Throws std::runtime_error for a bad id.
    std::string_view decode(std::int32_t id) const;

private:
    enum class Rules { smollm, llama3, gpt2_default };
    struct Scratch;

    void encode_plain(std::string_view text, Scratch& s, std::vector<std::int32_t>& out) const;
    void encode_word(Scratch& s, std::vector<std::int32_t>& out) const;

    Rules rules_ = Rules::gpt2_default;
    bool whole_word_first_ = false;       // llama-bpe: a word that is a token skips merging
    detail::StringTable tokens_;          // token texts; string i is token id i
    detail::StringTable merges_;          // merge texts "left right"; string r has rank r
    std::vector<std::int32_t> specials_;  // ids matched as literal text, longest text first
    std::string pieces_;                  // what decode() returns, all tokens back to back
    std::vector<std::uint32_t> piece_begin_;
    std::int32_t byte_token_[256] = {};   // token whose text is that single raw byte, or -1
};

// ---------------------------------------------------------------------------------------
// Implementation.

namespace detail {

// Character classes the word-cutting rules look at.
inline constexpr std::uint8_t kOther = 0, kLetter = 1, kNumber = 2, kPunct = 3, kSpace = 4;
inline constexpr std::uint8_t kEnd = 5;  // "past the end of the piece"

// Unicode general categories reduced to kOther, kLetter (\p{L}), kNumber (\p{N}) and kPunct
// (\p{P}), as runs over the code points: entry = (first code point of the run << 2) | class,
// and a run lasts until the next entry. The categories are those of llama.cpp's
// src/unicode-data.cpp at commit af5c583, so that text is cut into words at exactly the
// places llama.cpp cuts it. Whitespace is tested separately by is_space().
inline constexpr std::uint32_t kClassRuns[] = {
    0x0000000, 0x0000087, 0x0000090, 0x0000097, 0x00000ac, 0x00000b3, 0x00000c2, 0x00000eb,
    0x00000f0, 0x00000ff, 0x0000105, 0x000016f, 0x0000178, 0x000017f, 0x0000180, 0x0000185,
    0x00001ef, 0x00001f0, 0x00001f7, 0x00001f8, 0x0000287, 0x0000288, 0x000029f, 0x00002a0,
    0x00002a9, 0x00002af, 0x00002b0, 0x00002ca, 0x00002d0, 0x00002d5, 0x00002db, 0x00002e0,
    0x00002e6, 0x00002e9, 0x00002ef, 0x00002f2, 0x00002ff, 0x0000301, 0x000035c, 0x0000361,
    0x00003dc, 0x00003e1, 0x0000b08, 0x0000b19, 0x0000b48, 0x0000b81, 0x0000b94, 0x0000bb1,
    0x0000bb4, 0x0000bb9, 0x0000bbc, 0x0000dc1, 0x0000dd4, 0x0000dd9, 0x0000de0, 0x0000de9,
    0x0000dfb, 0x0000dfd, 0x0000e00, 0x0000e19, 0x0000e1f, 0x0000e21, 0x0000e2c, 0x0000e31,
    0x0000e34, 0x0000e39, 0x0000e88, 0x0000e8d, 0x0000fd8, 0x0000fdd, 0x0001208, 0x0001229,
    0x00014c0, 0x00014c5, 0x000155c, 0x0001565, 0x000156b, 0x0001581, 0x0001627, 0x000162c,
    0x00016fb, 0x00016fc, 0x0001703, 0x0001704, 0x000170f, 0x0001710, 0x000171b, 0x000171c,
    0x0001741, 0x00017ac, 0x00017bd, 0x00017cf, 0x00017d4, 0x0001827, 0x000182c, 0x0001833,
    0x0001838, 0x000186f, 0x0001870, 0x0001877, 0x0001881, 0x000192c, 0x0001982, 0x00019ab,
    0x00019b9, 0x00019c0, 0x00019c5, 0x0001b53, 0x0001b55, 0x0001b58, 0x0001b95, 0x0001b9c,
    0x0001bb9, 0x0001bc2, 0x0001be9, 0x0001bf4, 0x0001bfd, 0x0001c03, 0x0001c38, 0x0001c41,
    0x0001c44, 0x0001c49, 0x0001cc0, 0x0001d35, 0x0001e98, 0x0001ec5, 0x0001ec8, 0x0001f02,
    0x0001f29, 0x0001fac, 0x0001fd1, 0x0001fd8, 0x0001fdf, 0x0001fe9, 0x0001fec, 0x0002001,
    0x0002058, 0x0002069, 0x000206c, 0x0002091, 0x0002094, 0x00020a1, 0x00020a4, 0x00020c3,
    0x00020fc, 0x0002101, 0x0002164, 0x000217b, 0x000217c, 0x0002181, 0x00021ac, 0x00021c1,
    0x0002220, 0x0002225, 0x000223c, 0x0002281, 0x0002328, 0x0002411, 0x00024e8, 0x00024f5,
    0x00024f8, 0x0002541, 0x0002544, 0x0002561, 0x0002588, 0x0002593, 0x000259a, 0x00025c3,
    0x00025c5, 0x0002604, 0x0002615, 0x0002634, 0x000263d, 0x0002644, 0x000264d, 0x00026a4,
    0x00026a9, 0x00026c4, 0x00026c9, 0x00026cc, 0x00026d9, 0x00026e8, 0x00026f5, 0x00026f8,
    0x0002739, 0x000273c, 0x0002771, 0x0002778, 0x000277d, 0x0002788, 0x000279a, 0x00027c1,
    0x00027c8, 0x00027d2, 0x00027e8, 0x00027f1, 0x00027f7, 0x00027f8, 0x0002815, 0x000282c,
    0x000283d, 0x0002844, 0x000284d, 0x00028a4, 0x00028a9, 0x00028c4, 0x00028c9, 0x00028d0,
    0x00028d5, 0x00028dc, 0x00028e1, 0x00028e8, 0x0002965, 0x0002974, 0x0002979, 0x000297c,
    0x000299a, 0x00029c0, 0x00029c9, 0x00029d4, 0x00029db, 0x00029dc, 0x0002a15, 0x0002a38,
    0x0002a3d, 0x0002a48, 0x0002a4d, 0x0002aa4, 0x0002aa9, 0x0002ac4, 0x0002ac9, 0x0002ad0,
    0x0002ad5, 0x0002ae8, 0x0002af5, 0x0002af8, 0x0002b41, 0x0002b44, 0x0002b81, 0x0002b88,
    0x0002b9a, 0x0002bc3, 0x0002bc4, 0x0002be5, 0x0002be8, 0x0002c15, 0x0002c34, 0x0002c3d,
    0x0002c44, 0x0002c4d, 0x0002ca4, 0x0002ca9, 0x0002cc4, 0x0002cc9, 0x0002cd0, 0x0002cd5,
    0x0002ce8, 0x0002cf5, 0x0002cf8, 0x0002d71, 0x0002d78, 0x0002d7d, 0x0002d88, 0x0002d9a,
    0x0002dc0, 0x0002dc5, 0x0002dca, 0x0002de0, 0x0002e0d, 0x0002e10, 0x0002e15, 0x0002e2c,
    0x0002e39, 0x0002e44, 0x0002e49, 0x0002e58, 0x0002e65, 0x0002e6c, 0x0002e71, 0x0002e74,
    0x0002e79, 0x0002e80, 0x0002e8d, 0x0002e94, 0x0002ea1, 0x0002eac, 0x0002eb9, 0x0002ee8,
    0x0002f41, 0x0002f44, 0x0002f9a, 0x0002fcc, 0x0003015, 0x0003034, 0x0003039, 0x0003044,
    0x0003049, 0x00030a4, 0x00030a9, 0x00030e8, 0x00030f5, 0x00030f8, 0x0003161, 0x000316c,
    0x0003175, 0x0003178, 0x0003181, 0x0003188, 0x000319a, 0x00031c0, 0x00031df, 0x00031e2,
    0x00031fc, 0x0003201, 0x0003204, 0x0003213, 0x0003215, 0x0003234, 0x0003239, 0x0003244,
    0x0003249, 0x00032a4, 0x00032a9, 0x00032d0, 0x00032d5, 0x00032e8, 0x00032f5, 0x00032f8,
    0x0003375, 0x000337c, 0x0003381, 0x0003388, 0x000339a, 0x00033c0, 0x00033c5, 0x00033cc,
    0x0003411, 0x0003434, 0x0003439, 0x0003444, 0x0003449, 0x00034ec, 0x00034f5, 0x00034f8,
    0x0003539, 0x000353c, 0x0003551, 0x000355c, 0x0003562, 0x000357d, 0x0003588, 0x000359a,
    0x00035e4, 0x00035e9, 0x0003600, 0x0003615, 0x000365c, 0x0003669, 0x00036c8, 0x00036cd,
    0x00036f0, 0x00036f5, 0x00036f8, 0x0003701, 0x000371c, 0x000379a, 0x00037c0, 0x00037d3,
    0x00037d4, 0x0003805, 0x00038c4, 0x00038c9, 0x00038d0, 0x0003901, 0x000391c, 0x000393f,
    0x0003942, 0x000396b, 0x0003970, 0x0003a05, 0x0003a0c, 0x0003a11, 0x0003a14, 0x0003a19,
    0x0003a2c, 0x0003a31, 0x0003a90, 0x0003a95, 0x0003a98, 0x0003a9d, 0x0003ac4, 0x0003ac9,
    0x0003ad0, 0x0003af5, 0x0003af8, 0x0003b01, 0x0003b14, 0x0003b19, 0x0003b1c, 0x0003b42,
    0x0003b68, 0x0003b71, 0x0003b80, 0x0003c01, 0x0003c04, 0x0003c13, 0x0003c4c, 0x0003c53,
    0x0003c54, 0x0003c82, 0x0003cd0, 0x0003ceb, 0x0003cf8, 0x0003d01, 0x0003d20, 0x0003d25,
    0x0003db4, 0x0003e17, 0x0003e18, 0x0003e21, 0x0003e34, 0x0003f43, 0x0003f54, 0x0003f67,
    0x0003f6c, 0x0004001, 0x00040ac, 0x00040fd, 0x0004102, 0x000412b, 0x0004141, 0x0004158,
    0x0004169, 0x0004178, 0x0004185, 0x0004188, 0x0004195, 0x000419c, 0x00041b9, 0x00041c4,
    0x00041d5, 0x0004208, 0x0004239, 0x000423c, 0x0004242, 0x0004268, 0x0004281, 0x0004318,
    0x000431d, 0x0004320, 0x0004335, 0x0004338, 0x0004341, 0x00043ef, 0x00043f1, 0x0004924,
    0x0004929, 0x0004938, 0x0004941, 0x000495c, 0x0004961, 0x0004964, 0x0004969, 0x0004978,
    0x0004981, 0x0004a24, 0x0004a29, 0x0004a38, 0x0004a41, 0x0004ac4, 0x0004ac9, 0x0004ad8,
    0x0004ae1, 0x0004afc, 0x0004b01, 0x0004b04, 0x0004b09, 0x0004b18, 0x0004b21, 0x0004b5c,
    0x0004b61, 0x0004c44, 0x0004c49, 0x0004c58, 0x0004c61, 0x0004d6c, 0x0004d83, 0x0004da6,
    0x0004df4, 0x0004e01, 0x0004e40, 0x0004e81, 0x0004fd8, 0x0004fe1, 0x0004ff8, 0x0005003,
    0x0005005, 0x00059b4, 0x00059bb, 0x00059bd, 0x0005a00, 0x0005a05, 0x0005a6f, 0x0005a74,
    0x0005a81, 0x0005baf, 0x0005bba, 0x0005bc5, 0x0005be4, 0x0005c01, 0x0005c48, 0x0005c7d,
    0x0005cc8, 0x0005cd7, 0x0005cdc, 0x0005d01, 0x0005d48, 0x0005d81, 0x0005db4, 0x0005db9,
    0x0005dc4, 0x0005e01, 0x0005ed0, 0x0005f53, 0x0005f5d, 0x0005f63, 0x0005f6c, 0x0005f71,
    0x0005f74, 0x0005f82, 0x0005fa8, 0x0005fc2, 0x0005fe8, 0x0006003, 0x000602c, 0x0006042,
    0x0006068, 0x0006081, 0x00061e4, 0x0006201, 0x0006214, 0x000621d, 0x00062a4, 0x00062a9,
    0x00062ac, 0x00062c1, 0x00063d8, 0x0006401, 0x000647c, 0x0006513, 0x000651a, 0x0006541,
    0x00065b8, 0x00065c1, 0x00065d4, 0x0006601, 0x00066b0, 0x00066c1, 0x0006728, 0x0006742,
    0x000676c, 0x0006801, 0x000685c, 0x000687b, 0x0006881, 0x0006954, 0x0006a02, 0x0006a28,
    0x0006a42, 0x0006a68, 0x0006a83, 0x0006a9d, 0x0006aa3, 0x0006ab8, 0x0006c15, 0x0006cd0,
    0x0006d15, 0x0006d34, 0x0006d42, 0x0006d6b, 0x0006d84, 0x0006df7, 0x0006dfc, 0x0006e0d,
    0x0006e84, 0x0006eb9, 0x0006ec2, 0x0006ee9, 0x0006f98, 0x0006ff3, 0x0007001, 0x0007090,
    0x00070ef, 0x0007102, 0x0007128, 0x0007135, 0x0007142, 0x0007169, 0x00071fb, 0x0007201,
    0x0007224, 0x0007241, 0x00072ec, 0x00072f5, 0x0007303, 0x0007320, 0x000734f, 0x0007350,
    0x00073a5, 0x00073b4, 0x00073b9, 0x00073d0, 0x00073d5, 0x00073dc, 0x00073e9, 0x00073ec,
    0x0007401, 0x0007700, 0x0007801, 0x0007c58, 0x0007c61, 0x0007c78, 0x0007c81, 0x0007d18,
    0x0007d21, 0x0007d38, 0x0007d41, 0x0007d60, 0x0007d65, 0x0007d68, 0x0007d6d, 0x0007d70,
    0x0007d75, 0x0007d78, 0x0007d7d, 0x0007df8, 0x0007e01, 0x0007ed4, 0x0007ed9, 0x0007ef4,
    0x0007ef9, 0x0007efc, 0x0007f09, 0x0007f14, 0x0007f19, 0x0007f34, 0x0007f41, 0x0007f50,
    0x0007f59, 0x0007f70, 0x0007f81, 0x0007fb4, 0x0007fc9, 0x0007fd4, 0x0007fd9, 0x0007ff4,
    0x0008043, 0x00080a0, 0x00080c3, 0x0008110, 0x0008117, 0x0008148, 0x000814f, 0x000817c,
    0x00081c2, 0x00081c5, 0x00081c8, 0x00081d2, 0x00081e8, 0x00081f7, 0x00081fd, 0x0008202,
    0x0008228, 0x0008237, 0x000823c, 0x0008241, 0x0008274, 0x0008409, 0x000840c, 0x000841d,
    0x0008420, 0x0008429, 0x0008450, 0x0008455, 0x0008458, 0x0008465, 0x0008478, 0x0008491,
    0x0008494, 0x0008499, 0x000849c, 0x00084a1, 0x00084a4, 0x00084a9, 0x00084b8, 0x00084bd,
    0x00084e8, 0x00084f1, 0x0008500, 0x0008515, 0x0008528, 0x0008539, 0x000853c, 0x0008542,
    0x000860d, 0x0008616, 0x0008628, 0x0008c23, 0x0008c30, 0x0008ca7, 0x0008cac, 0x0009182,
    0x0009270, 0x00093aa, 0x0009400, 0x0009da3, 0x0009dda, 0x0009e50, 0x0009f17, 0x0009f1c,
    0x0009f9b, 0x0009fc0, 0x000a60f, 0x000a664, 0x000a763, 0x000a770, 0x000a7f3, 0x000a7f8,
    0x000b001, 0x000b394, 0x000b3ad, 0x000b3bc, 0x000b3c9, 0x000b3d0, 0x000b3e7, 0x000b3f6,
    0x000b3fb, 0x000b401, 0x000b498, 0x000b49d, 0x000b4a0, 0x000b4b5, 0x000b4b8, 0x000b4c1,
    0x000b5a0, 0x000b5bd, 0x000b5c3, 0x000b5c4, 0x000b601, 0x000b65c, 0x000b681, 0x000b69c,
    0x000b6a1, 0x000b6bc, 0x000b6c1, 0x000b6dc, 0x000b6e1, 0x000b6fc, 0x000b701, 0x000b71c,
    0x000b721, 0x000b73c, 0x000b741, 0x000b75c, 0x000b761, 0x000b77c, 0x000b803, 0x000b8bd,
    0x000b8c3, 0x000b940, 0x000b94b, 0x000b978, 0x000c007, 0x000c010, 0x000c015, 0x000c01e,
    0x000c023, 0x000c048, 0x000c053, 0x000c080, 0x000c086, 0x000c0a8, 0x000c0c3, 0x000c0c5,
    0x000c0d8, 0x000c0e2, 0x000c0ed, 0x000c0f7, 0x000c0f8, 0x000c105, 0x000c25c, 0x000c275,
    0x000c283, 0x000c285, 0x000c3ef, 0x000c3f1, 0x000c400, 0x000c415, 0x000c4c0, 0x000c4c5,
    0x000c63c, 0x000c64a, 0x000c658, 0x000c681, 0x000c700, 0x000c7c1, 0x000c800, 0x000c882,
    0x000c8a8, 0x000c922, 0x000c940, 0x000c946, 0x000c980, 0x000ca02, 0x000ca28, 0x000cac6,
    0x000cb00, 0x000d001, 0x0013700, 0x0013801, 0x0029234, 0x0029341, 0x00293fb, 0x0029401,
    0x0029837, 0x0029841, 0x0029882, 0x00298a9, 0x00298b0, 0x0029901, 0x00299bc, 0x00299cf,
    0x00299d0, 0x00299fb, 0x00299fd, 0x0029a78, 0x0029a81, 0x0029b9a, 0x0029bc0, 0x0029bcb,
    0x0029be0, 0x0029c5d, 0x0029c80, 0x0029c89, 0x0029e24, 0x0029e2d, 0x0029f2c, 0x0029f41,
    0x0029f48, 0x0029f4d, 0x0029f50, 0x0029f55, 0x0029f68, 0x0029fc9, 0x002a008, 0x002a00d,
    0x002a018, 0x002a01d, 0x002a02c, 0x002a031, 0x002a08c, 0x002a0c2, 0x002a0d8, 0x002a101,
    0x002a1d3, 0x002a1e0, 0x002a209, 0x002a2d0, 0x002a33b, 0x002a342, 0x002a368, 0x002a3c9,
    0x002a3e3, 0x002a3ed, 0x002a3f3, 0x002a3f5, 0x002a3fc, 0x002a402, 0x002a429, 0x002a498,
    0x002a4bb, 0x002a4c1, 0x002a51c, 0x002a57f, 0x002a581, 0x002a5f4, 0x002a611, 0x002a6cc,
    0x002a707, 0x002a738, 0x002a73d, 0x002a742, 0x002a768, 0x002a77b, 0x002a781, 0x002a794,
    0x002a799, 0x002a7c2, 0x002a7e9, 0x002a7fc, 0x002a801, 0x002a8a4, 0x002a901, 0x002a90c,
    0x002a911, 0x002a930, 0x002a942, 0x002a968, 0x002a973, 0x002a981, 0x002a9dc, 0x002a9e9,
    0x002a9ec, 0x002a9f9, 0x002aac0, 0x002aac5, 0x002aac8, 0x002aad5, 0x002aadc, 0x002aae5,
    0x002aaf8, 0x002ab01, 0x002ab04, 0x002ab09, 0x002ab0c, 0x002ab6d, 0x002ab7b, 0x002ab81,
    0x002abac, 0x002abc3, 0x002abc9, 0x002abd4, 0x002ac05, 0x002ac1c, 0x002ac25, 0x002ac3c,
    0x002ac45, 0x002ac5c, 0x002ac81, 0x002ac9c, 0x002aca1, 0x002acbc, 0x002acc1, 0x002ad6c,
    0x002ad71, 0x002ada8, 0x002adc1, 0x002af8c, 0x002afaf, 0x002afb0, 0x002afc2, 0x002afe8,
    0x002b001, 0x0035e90, 0x0035ec1, 0x0035f1c, 0x0035f2d, 0x0035ff0, 0x003e401, 0x003e9b8,
    0x003e9c1, 0x003eb68, 0x003ec01, 0x003ec1c, 0x003ec4d, 0x003ec60, 0x003ec75, 0x003ec78,
    0x003ec7d, 0x003eca4, 0x003eca9, 0x003ecdc, 0x003ece1, 0x003ecf4, 0x003ecf9, 0x003ecfc,
    0x003ed01, 0x003ed08, 0x003ed0d, 0x003ed14, 0x003ed19, 0x003eec8, 0x003ef4d, 0x003f4fb,
    0x003f500, 0x003f541, 0x003f640, 0x003f649, 0x003f720, 0x003f7c1, 0x003f7f0, 0x003f843,
    0x003f868, 0x003f8c3, 0x003f94c, 0x003f953, 0x003f988, 0x003f98f, 0x003f990, 0x003f9a3,
    0x003f9a4, 0x003f9ab, 0x003f9b0, 0x003f9c1, 0x003f9d4, 0x003f9d9, 0x003fbf4, 0x003fc07,
    0x003fc10, 0x003fc17, 0x003fc2c, 0x003fc33, 0x003fc42, 0x003fc6b, 0x003fc70, 0x003fc7f,
    0x003fc85, 0x003fcef, 0x003fcf8, 0x003fcff, 0x003fd00, 0x003fd05, 0x003fd6f, 0x003fd70,
    0x003fd77, 0x003fd78, 0x003fd7f, 0x003fd99, 0x003fefc, 0x003ff09, 0x003ff20, 0x003ff29,
    0x003ff40, 0x003ff49, 0x003ff60, 0x003ff69, 0x003ff74, 0x0040001, 0x0040030, 0x0040035,
    0x004009c, 0x00400a1, 0x00400ec, 0x00400f1, 0x00400f8, 0x00400fd, 0x0040138, 0x0040141,
    0x0040178, 0x0040201, 0x00403ec, 0x0040403, 0x004040c, 0x004041e, 0x00404d0, 0x0040502,
    0x00405e4, 0x004062a, 0x0040630, 0x0040a01, 0x0040a74, 0x0040a81, 0x0040b44, 0x0040b86,
    0x0040bf0, 0x0040c01, 0x0040c82, 0x0040c90, 0x0040cb5, 0x0040d06, 0x0040d09, 0x0040d2a,
    0x0040d2c, 0x0040d41, 0x0040dd8, 0x0040e01, 0x0040e78, 0x0040e7f, 0x0040e81, 0x0040f10,
    0x0040f21, 0x0040f43, 0x0040f46, 0x0040f58, 0x0041001, 0x0041278, 0x0041282, 0x00412a8,
    0x00412c1, 0x0041350, 0x0041361, 0x00413f0, 0x0041401, 0x00414a0, 0x00414c1, 0x0041590,
    0x00415bf, 0x00415c1, 0x00415ec, 0x00415f1, 0x004162c, 0x0041631, 0x004164c, 0x0041651,
    0x0041658, 0x004165d, 0x0041688, 0x004168d, 0x00416c8, 0x00416cd, 0x00416e8, 0x00416ed,
    0x00416f4, 0x0041801, 0x0041cdc, 0x0041d01, 0x0041d58, 0x0041d81, 0x0041da0, 0x0041e01,
    0x0041e18, 0x0041e1d, 0x0041ec4, 0x0041ec9, 0x0041eec, 0x0042001, 0x0042018, 0x0042021,
    0x0042024, 0x0042029, 0x00420d8, 0x00420dd, 0x00420e4, 0x00420f1, 0x00420f4, 0x00420fd,
    0x0042158, 0x004215f, 0x0042162, 0x0042181, 0x00421dc, 0x00421e6, 0x0042201, 0x004227c,
    0x004229e, 0x00422c0, 0x0042381, 0x00423cc, 0x00423d1, 0x00423d8, 0x00423ee, 0x0042401,
    0x004245a, 0x0042470, 0x004247f, 0x0042481, 0x00424e8, 0x00424ff, 0x0042500, 0x0042601,
    0x00426e0, 0x00426f2, 0x00426f9, 0x0042702, 0x0042740, 0x004274a, 0x0042801, 0x0042804,
    0x0042841, 0x0042850, 0x0042855, 0x0042860, 0x0042865, 0x00428d8, 0x0042902, 0x0042924,
    0x0042943, 0x0042964, 0x0042981, 0x00429f6, 0x00429ff, 0x0042a01, 0x0042a76, 0x0042a80,
    0x0042b01, 0x0042b20, 0x0042b25, 0x0042b94, 0x0042bae, 0x0042bc3, 0x0042bdc, 0x0042c01,
    0x0042cd8, 0x0042ce7, 0x0042d01, 0x0042d58, 0x0042d62, 0x0042d81, 0x0042dcc, 0x0042de2,
    0x0042e01, 0x0042e48, 0x0042e67, 0x0042e74, 0x0042ea6, 0x0042ec0, 0x0043001, 0x0043124,
    0x0043201, 0x00432cc, 0x0043301, 0x00433cc, 0x00433ea, 0x0043401, 0x0043490, 0x00434c2,
    0x00434e8, 0x0043982, 0x00439fc, 0x0043a01, 0x0043aa8, 0x0043ab7, 0x0043ab8, 0x0043ac1,
    0x0043ac8, 0x0043c01, 0x0043c76, 0x0043c9d, 0x0043ca0, 0x0043cc1, 0x0043d18, 0x0043d46,
    0x0043d57, 0x0043d68, 0x0043dc1, 0x0043e08, 0x0043e1b, 0x0043e28, 0x0043ec1, 0x0043f16,
    0x0043f30, 0x0043f81, 0x0043fdc, 0x004400d, 0x00440e0, 0x004411f, 0x0044138, 0x004414a,
    0x00441c0, 0x00441c5, 0x00441cc, 0x00441d5, 0x00441d8, 0x004420d, 0x00442c0, 0x00442ef,
    0x00442f4, 0x00442fb, 0x0044308, 0x0044341, 0x00443a4, 0x00443c2, 0x00443e8, 0x004440d,
    0x004449c, 0x00444da, 0x0044503, 0x0044511, 0x0044514, 0x004451d, 0x0044520, 0x0044541,
    0x00445cc, 0x00445d3, 0x00445d9, 0x00445dc, 0x004460d, 0x00446cc, 0x0044705, 0x0044717,
    0x0044724, 0x0044737, 0x0044738, 0x0044742, 0x0044769, 0x004476f, 0x0044771, 0x0044777,
    0x0044780, 0x0044786, 0x00447d4, 0x0044801, 0x0044848, 0x004484d, 0x00448b0, 0x00448e3,
    0x00448f8, 0x00448fd, 0x0044904, 0x0044a01, 0x0044a1c, 0x0044a21, 0x0044a24, 0x0044a29,
    0x0044a38, 0x0044a3d, 0x0044a78, 0x0044a7d, 0x0044aa7, 0x0044aa8, 0x0044ac1, 0x0044b7c,
    0x0044bc2, 0x0044be8, 0x0044c15, 0x0044c34, 0x0044c3d, 0x0044c44, 0x0044c4d, 0x0044ca4,
    0x0044ca9, 0x0044cc4, 0x0044cc9, 0x0044cd0, 0x0044cd5, 0x0044ce8, 0x0044cf5, 0x0044cf8,
    0x0044d41, 0x0044d44, 0x0044d75, 0x0044d88, 0x0045001, 0x00450d4, 0x004511d, 0x004512f,
    0x0045142, 0x004516b, 0x0045170, 0x0045177, 0x0045178, 0x004517d, 0x0045188, 0x0045201,
    0x00452c0, 0x0045311, 0x004531b, 0x004531d, 0x0045320, 0x0045342, 0x0045368, 0x0045601,
    0x00456bc, 0x0045707, 0x0045761, 0x0045770, 0x0045801, 0x00458c0, 0x0045907, 0x0045911,
    0x0045914, 0x0045942, 0x0045968, 0x0045983, 0x00459b4, 0x0045a01, 0x0045aac, 0x0045ae1,
    0x0045ae7, 0x0045ae8, 0x0045b02, 0x0045b28, 0x0045c01, 0x0045c6c, 0x0045cc2, 0x0045cf3,
    0x0045cfc, 0x0045d01, 0x0045d1c, 0x0046001, 0x00460b0, 0x00460ef, 0x00460f0, 0x0046281,
    0x0046382, 0x00463cc, 0x00463fd, 0x004641c, 0x0046425, 0x0046428, 0x0046431, 0x0046450,
    0x0046455, 0x004645c, 0x0046461, 0x00464c0, 0x00464fd, 0x0046500, 0x0046505, 0x0046508,
    0x0046513, 0x004651c, 0x0046542, 0x0046568, 0x0046681, 0x00466a0, 0x00466a9, 0x0046744,
    0x0046785, 0x004678b, 0x004678d, 0x0046790, 0x0046801, 0x0046804, 0x004682d, 0x00468cc,
    0x00468e9, 0x00468ec, 0x00468ff, 0x004691c, 0x0046941, 0x0046944, 0x0046971, 0x0046a28,
    0x0046a6b, 0x0046a75, 0x0046a7b, 0x0046a8c, 0x0046ac1, 0x0046be4, 0x0046c03, 0x0046c28,
    0x0047001, 0x0047024, 0x0047029, 0x00470bc, 0x0047101, 0x0047107, 0x0047118, 0x0047142,
    0x00471b4, 0x00471c3, 0x00471c9, 0x0047240, 0x0047401, 0x004741c, 0x0047421, 0x0047428,
    0x004742d, 0x00474c4, 0x0047519, 0x004751c, 0x0047542, 0x0047568, 0x0047581, 0x0047598,
    0x004759d, 0x00475a4, 0x00475a9, 0x0047628, 0x0047661, 0x0047664, 0x0047682, 0x00476a8,
    0x0047b81, 0x0047bcc, 0x0047bdf, 0x0047be4, 0x0047c09, 0x0047c0c, 0x0047c11, 0x0047c44,
    0x0047c49, 0x0047cd0, 0x0047d0f, 0x0047d42, 0x0047d68, 0x0047ec1, 0x0047ec4, 0x0047f02,
    0x0047f54, 0x0047fff, 0x0048001, 0x0048e68, 0x0049002, 0x00491bc, 0x00491c3, 0x00491d4,
    0x0049201, 0x0049510, 0x004be41, 0x004bfc7, 0x004bfcc, 0x004c001, 0x004d0c0, 0x004d105,
    0x004d11c, 0x0051001, 0x005191c, 0x005a001, 0x005a8e4, 0x005a901, 0x005a97c, 0x005a982,
    0x005a9a8, 0x005a9bb, 0x005a9c1, 0x005aafc, 0x005ab02, 0x005ab28, 0x005ab41, 0x005abb8,
    0x005abd7, 0x005abd8, 0x005ac01, 0x005acc0, 0x005acdf, 0x005acf0, 0x005ad01, 0x005ad13,
    0x005ad14, 0x005ad42, 0x005ad68, 0x005ad6e, 0x005ad88, 0x005ad8d, 0x005ade0, 0x005adf5,
    0x005ae40, 0x005b901, 0x005ba02, 0x005ba5f, 0x005ba6c, 0x005bc01, 0x005bd2c, 0x005bd41,
    0x005bd44, 0x005be4d, 0x005be80, 0x005bf81, 0x005bf8b, 0x005bf8d, 0x005bf90, 0x005c001,
    0x0061fe0, 0x0062001, 0x0063358, 0x0063401, 0x0063424, 0x006bfc1, 0x006bfd0, 0x006bfd5,
    0x006bff0, 0x006bff5, 0x006bffc, 0x006c001, 0x006c48c, 0x006c4c9, 0x006c4cc, 0x006c541,
    0x006c54c, 0x006c555, 0x006c558, 0x006c591, 0x006c5a0, 0x006c5c1, 0x006cbf0, 0x006f001,
    0x006f1ac, 0x006f1c1, 0x006f1f4, 0x006f201, 0x006f224, 0x006f241, 0x006f268, 0x006f27f,
    0x006f280, 0x0074b02, 0x0074b50, 0x0074b82, 0x0074bd0, 0x0074d82, 0x0074de4, 0x0075001,
    0x0075154, 0x0075159, 0x0075274, 0x0075279, 0x0075280, 0x0075289, 0x007528c, 0x0075295,
    0x007529c, 0x00752a5, 0x00752b4, 0x00752b9, 0x00752e8, 0x00752ed, 0x00752f0, 0x00752f5,
    0x0075310, 0x0075315, 0x0075418, 0x007541d, 0x007542c, 0x0075435, 0x0075454, 0x0075459,
    0x0075474, 0x0075479, 0x00754e8, 0x00754ed, 0x00754fc, 0x0075501, 0x0075514, 0x0075519,
    0x007551c, 0x0075529, 0x0075544, 0x0075549, 0x0075a98, 0x0075aa1, 0x0075b04, 0x0075b09,
    0x0075b6c, 0x0075b71, 0x0075bec, 0x0075bf1, 0x0075c54, 0x0075c59, 0x0075cd4, 0x0075cd9,
    0x0075d3c, 0x0075d41, 0x0075dbc, 0x0075dc1, 0x0075e24, 0x0075e29, 0x0075ea4, 0x0075ea9,
    0x0075f0c, 0x0075f11, 0x0075f30, 0x0075f3a, 0x0076000, 0x0076a1f, 0x0076a30, 0x0077c01,
    0x0077c7c, 0x0077c95, 0x0077cac, 0x00780c1, 0x00781b8, 0x0078401, 0x00784b4, 0x00784dd,
    0x00784f8, 0x0078502, 0x0078528, 0x0078539, 0x007853c, 0x0078a41, 0x0078ab8, 0x0078b01,
    0x0078bb0, 0x0078bc2, 0x0078be8, 0x0079341, 0x00793b0, 0x00793c2, 0x00793e8, 0x0079f81,
    0x0079f9c, 0x0079fa1, 0x0079fb0, 0x0079fb5, 0x0079fbc, 0x0079fc1, 0x0079ffc, 0x007a001,
    0x007a314, 0x007a31e, 0x007a340, 0x007a401, 0x007a510, 0x007a52d, 0x007a530, 0x007a542,
    0x007a568, 0x007a57b, 0x007a580, 0x007b1c6, 0x007b2b0, 0x007b2b6, 0x007b2c0, 0x007b2c6,
    0x007b2d4, 0x007b406, 0x007b4b8, 0x007b4be, 0x007b4f8, 0x007b801, 0x007b810, 0x007b815,
    0x007b880, 0x007b885, 0x007b88c, 0x007b891, 0x007b894, 0x007b89d, 0x007b8a0, 0x007b8a5,
    0x007b8cc, 0x007b8d1, 0x007b8e0, 0x007b8e5, 0x007b8e8, 0x007b8ed, 0x007b8f0, 0x007b909,
    0x007b90c, 0x007b91d, 0x007b920, 0x007b925, 0x007b928, 0x007b92d, 0x007b930, 0x007b935,
    0x007b940, 0x007b945, 0x007b94c, 0x007b951, 0x007b954, 0x007b95d, 0x007b960, 0x007b965,
    0x007b968, 0x007b96d, 0x007b970, 0x007b975, 0x007b978, 0x007b97d, 0x007b980, 0x007b985,
    0x007b98c, 0x007b991, 0x007b994, 0x007b99d, 0x007b9ac, 0x007b9b1, 0x007b9cc, 0x007b9d1,
    0x007b9e0, 0x007b9e5, 0x007b9f4, 0x007b9f9, 0x007b9fc, 0x007ba01, 0x007ba28, 0x007ba2d,
    0x007ba70, 0x007ba85, 0x007ba90, 0x007ba95, 0x007baa8, 0x007baad, 0x007baf0, 0x007c402,
    0x007c434, 0x007efc2, 0x007efe8, 0x0080001, 0x00a9b80, 0x00a9c01, 0x00adce8, 0x00add01,
    0x00ae078, 0x00ae081, 0x00b3a88, 0x00b3ac1, 0x00baf84, 0x00bafc1, 0x00bb978, 0x00be001,
    0x00be878, 0x00c0001, 0x00c4d2c, 0x00c4d41, 0x00c8ec0,
};

// The 25 code points llama.cpp counts as whitespace (\s).
inline bool is_space(std::uint32_t c) {
    return (c >= 0x09 && c <= 0x0D) || c == 0x20 || c == 0x85 || c == 0xA0 || c == 0x1680 ||
           (c >= 0x2000 && c <= 0x200A) || c == 0x2028 || c == 0x2029 || c == 0x202F ||
           c == 0x205F || c == 0x3000;
}

inline std::uint8_t char_class(std::uint32_t c) {
    if (is_space(c)) return kSpace;
    const std::uint32_t* run = std::upper_bound(std::begin(kClassRuns), std::end(kClassRuns), (c << 2) | 3u);
    return static_cast<std::uint8_t>(run[-1] & 3u);
}

// Reads the code point that starts at s[i] and moves i past it. A malformed or cut-off
// sequence, an overlong form or a value above U+10FFFF reads as U+FFFD and moves i by one
// byte only. llama.cpp treats bad input the same way, and the ids must match its ids.
inline std::uint32_t next_code_point(std::string_view s, std::size_t& i) {
    const auto at = [&](std::size_t k) { return static_cast<std::uint8_t>(s[i + k]); };
    const std::uint8_t lead = at(0);
    if (lead < 0x80) {
        ++i;
        return lead;
    }
    std::size_t extra;          // continuation bytes that must follow
    std::uint32_t c, smallest;  // value so far, smallest value allowed for this length
    if ((lead & 0xE0) == 0xC0) {
        extra = 1;
        c = lead & 0x1Fu;
        smallest = 0x80;
    } else if ((lead & 0xF0) == 0xE0) {
        extra = 2;
        c = lead & 0x0Fu;
        smallest = 0x800;
    } else if ((lead & 0xF8) == 0xF0) {
        extra = 3;
        c = lead & 0x07u;
        smallest = 0x10000;
    } else {
        ++i;  // a continuation byte, or 0xF8..0xFF, where a character should start
        return 0xFFFD;
    }
    if (i + extra >= s.size()) {
        ++i;
        return 0xFFFD;
    }
    for (std::size_t k = 1; k <= extra; ++k) {
        if ((at(k) & 0xC0) != 0x80) {
            ++i;
            return 0xFFFD;
        }
        c = (c << 6) | (at(k) & 0x3Fu);
    }
    if (c < smallest || c > 0x10FFFF) {
        ++i;
        return 0xFFFD;
    }
    i += extra + 1;
    return c;
}

inline void append_utf8(std::string& out, std::uint32_t c) {
    if (c < 0x80) {
        out += static_cast<char>(c);
    } else if (c < 0x800) {
        out += static_cast<char>(0xC0 | (c >> 6));
        out += static_cast<char>(0x80 | (c & 0x3F));
    } else if (c < 0x10000) {
        out += static_cast<char>(0xE0 | (c >> 12));
        out += static_cast<char>(0x80 | ((c >> 6) & 0x3F));
        out += static_cast<char>(0x80 | (c & 0x3F));
    } else {
        out += static_cast<char>(0xF0 | (c >> 18));
        out += static_cast<char>(0x80 | ((c >> 12) & 0x3F));
        out += static_cast<char>(0x80 | ((c >> 6) & 0x3F));
        out += static_cast<char>(0x80 | (c & 0x3F));
    }
}

// GPT-2's byte-to-character map. Vocabulary entries store every byte as a printable
// character: bytes that are already printable stand for themselves, and the other 68
// (control bytes, space, DEL, ...) move to U+0100..U+0143 in byte order. That is why the
// space in " the" is spelled U+0120 'Ġ' in the vocabulary.
constexpr std::uint32_t byte_to_char(std::uint8_t b) {
    if ((b >= 0x21 && b <= 0x7E) || (b >= 0xA1 && b <= 0xAC) || b >= 0xAE) return b;
    if (b <= 0x20) return 0x100u + b;            // 0x00..0x20 -> U+0100..U+0120
    if (b <= 0xA0) return 0x121u + (b - 0x7Fu);  // 0x7F..0xA0 -> U+0121..U+0142
    return 0x143;                                // 0xAD       -> U+0143
}

// The inverse of byte_to_char, or -1 for a character that stands for no byte.
constexpr int char_to_byte(std::uint32_t c) {
    if (c < 0x100) return byte_to_char(static_cast<std::uint8_t>(c)) == c ? static_cast<int>(c) : -1;
    if (c <= 0x120) return static_cast<int>(c - 0x100);
    if (c <= 0x142) return static_cast<int>(c - 0x121 + 0x7F);
    return c == 0x143 ? 0xAD : -1;
}

// Texts llama.cpp always treats as control tokens, because they mark the end of generation.
inline constexpr std::string_view kEndMarkers[] = {
    "<|eot_id|>", "<|eot|>", "<|im_end|>", "<|end|>", "<|return|>", "<|call|>", "<|flush|>",
    "<|calls|>", "<end_of_turn>", "<|endoftext|>", "</s>", "<|eom_id|>", "<EOT>", "_<EOT>",
    "[EOT]", "[EOS]", "<|end_of_text|>", "<end_of_utterance>", "<eos>", "<turn|>",
    "<|tool_response>", "<\xEF\xBD\x9C" "end\xE2\x96\x81of\xE2\x96\x81sentence\xEF\xBD\x9C>", // NOLINT(bugprone-suspicious-missing-comma)
    "[e~[", "<|ifm|im_end|>",
};

// Token attributes, from tokenizer.ggml.token_type.
inline constexpr std::uint8_t kNormal = 1, kUnknown = 2, kControl = 4, kUserDefined = 8, kUnused = 16, kByte = 32;

inline std::uint8_t attributes(std::int32_t type) {
    switch (type) {
        case 1: return kNormal;
        case 2: return kUnknown;
        case 3: return kControl;
        case 4: return kUserDefined;
        case 5: return kUnused;
        case 6: return kByte;
        default: return 0;  // 0 (undefined) and anything unknown
    }
}

// FNV-1a over the bytes of a, b and c in turn (the hash of the three joined), then mixed.
inline std::uint64_t hash_text(std::string_view a, std::string_view b, std::string_view c) {
    std::uint64_t h = 0xCBF29CE484222325ull;
    for (const std::string_view part : {a, b, c}) {
        for (const char ch : part) h = (h ^ static_cast<std::uint8_t>(ch)) * 0x100000001B3ull;
    }
    h ^= h >> 29;
    h *= 0x9E3779B97F4A7C15ull;
    return h ^ (h >> 32);
}

inline constexpr std::uint64_t kEmptySlot = ~std::uint64_t{0};
inline constexpr std::uint64_t kTagBits = ~std::uint64_t{0} << 32;

inline void StringTable::reserve(std::size_t count, std::size_t bytes) {
    begin_.reserve(count + 1);
    text_.reserve(bytes);
}

inline void StringTable::add(std::string_view s) {
    text_.append(s);
    begin_.push_back(static_cast<std::uint32_t>(text_.size()));
}

inline std::string_view StringTable::operator[](std::int32_t i) const {
    const auto k = static_cast<std::size_t>(i);
    return std::string_view(text_).substr(begin_[k], begin_[k + 1] - begin_[k]);
}

inline void StringTable::start_index() {
    std::size_t n = 16;  // a power of two, at least twice the number of strings
    while (n < 2 * begin_.size()) n *= 2;
    slots_.assign(n, kEmptySlot);
}

// The slot holding the findable string equal to a+b+c, or else the empty slot where it
// would go. The hash's upper half is kept in the slot so that most other slots are passed
// over without looking at their text.
inline std::size_t StringTable::probe(std::string_view a, std::string_view b, std::string_view c,
                                      std::uint64_t hash) const {
    const std::size_t mask = slots_.size() - 1;
    for (std::size_t i = static_cast<std::size_t>(hash) & mask;; i = (i + 1) & mask) {
        const std::uint64_t slot = slots_[i];
        if (slot == kEmptySlot) return i;
        if ((slot & kTagBits) != (hash & kTagBits)) continue;
        const std::string_view s = (*this)[static_cast<std::int32_t>(slot & ~kTagBits)];
        if (s.size() == a.size() + b.size() + c.size() && s.substr(0, a.size()) == a &&
            s.substr(a.size(), b.size()) == b && s.substr(a.size() + b.size()) == c) {
            return i;
        }
    }
}

inline std::int32_t StringTable::insert(std::int32_t i) {
    const std::string_view s = (*this)[i];
    const std::uint64_t hash = hash_text(s, {}, {});
    const std::size_t at = probe(s, {}, {}, hash);
    if (slots_[at] != kEmptySlot) return static_cast<std::int32_t>(slots_[at] & ~kTagBits);
    slots_[at] = (hash & kTagBits) | static_cast<std::uint32_t>(i);
    return -1;
}

inline std::int32_t StringTable::find(std::string_view a, std::string_view b, std::string_view c) const {
    const std::uint64_t slot = slots_[probe(a, b, c, hash_text(a, b, c))];
    return slot == kEmptySlot ? -1 : static_cast<std::int32_t>(slot & ~kTagBits);
}

// Word cutting. A text is a list of code points with their classes; it is cut in passes,
// each pass cutting every piece the previous pass produced. A piece is a length in code
// points. The rules reproduce llama.cpp's matchers, quirks included, rather than the
// regular expressions written in the model's tokenizer.json.
struct Text {
    const std::uint32_t* cp;  // code points
    const std::uint8_t* cl;   // their classes
};
using Pieces = std::vector<std::size_t>;
using Pass = void (*)(const Text&, std::size_t begin, std::size_t end, Pieces& out);

inline void refine(const Text& t, Pieces& pieces, Pieces& scratch, Pass pass) {
    scratch.clear();
    std::size_t begin = 0;
    for (const std::size_t n : pieces) {
        pass(t, begin, begin + n, scratch);
        begin += n;
    }
    pieces.swap(scratch);
}

// GPT-2 rules: 's|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+
// Returns the end of the word that starts at pos.
inline std::size_t gpt2_word_end(const Text& t, std::size_t pos, std::size_t end) {
    const auto cls = [&](std::size_t i) { return i < end ? t.cl[i] : kEnd; };
    const std::uint32_t c = t.cp[pos];
    if (c == '\'' && pos + 1 < end) {
        const std::uint32_t c1 = t.cp[pos + 1];
        if (c1 == 's' || c1 == 't' || c1 == 'm' || c1 == 'd') return pos + 2;
        if (pos + 2 < end) {
            const std::uint32_t c2 = t.cp[pos + 2];
            if ((c1 == 'r' && c2 == 'e') || (c1 == 'v' && c2 == 'e') || (c1 == 'l' && c2 == 'l')) return pos + 3;
        }
    }
    std::size_t q = c == ' ' ? pos + 1 : pos;  // an optional leading space
    const std::uint8_t k = cls(q);
    if (k == kLetter || k == kNumber) {
        while (cls(q) == k) ++q;
        return q;
    }
    if (k == kOther || k == kPunct) {
        while (cls(q) == kOther || cls(q) == kPunct) ++q;
        return q;
    }
    std::size_t n = 0;  // a run of whitespace: all of it, or all but the last one when
    while (cls(pos + n) == kSpace) ++n;  // something other than whitespace follows
    if (n > 1 && pos + n < end) return pos + n - 1;
    return pos + std::max<std::size_t>(n, 1);
}

// Llama 3 rules: (?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}|
//                 ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+
inline std::size_t llama3_word_end(const Text& t, std::size_t pos, std::size_t end) {
    const auto cls = [&](std::size_t i) { return i < end ? t.cl[i] : kEnd; };
    const auto lower = [](std::uint32_t c) { return c >= 'A' && c <= 'Z' ? c + 32 : c; };
    const auto newline = [&](std::size_t i) { return t.cp[i] == '\r' || t.cp[i] == '\n'; };
    const std::uint32_t c = t.cp[pos];
    const std::uint8_t k = t.cl[pos];
    if (c == '\'' && pos + 1 < end) {
        const std::uint32_t c1 = lower(t.cp[pos + 1]);
        if (c1 == 's' || c1 == 't' || c1 == 'm' || c1 == 'd') return pos + 2;
        if (pos + 2 < end) {
            const std::uint32_t c2 = lower(t.cp[pos + 2]);
            if ((c1 == 'r' && c2 == 'e') || (c1 == 'v' && c2 == 'e') || (c1 == 'l' && c2 == 'l')) return pos + 3;
        }
    }
    if (!newline(pos) && k != kNumber && (k == kLetter || cls(pos + 1) == kLetter)) {
        std::size_t q = pos + 1;  // letters, maybe after one character that is not one
        while (cls(q) == kLetter) ++q;
        return q;
    }
    if (k == kNumber) {
        std::size_t q = pos + 1;  // up to three digits
        while (q < pos + 3 && cls(q) == kNumber) ++q;
        return q;
    }
    std::size_t q = c == ' ' ? pos + 1 : pos;
    if (cls(q) != kSpace && cls(q) != kLetter && cls(q) != kNumber) {
        while (cls(q) == kOther || cls(q) == kPunct) ++q;  // punctuation and symbols,
        while (q < end && newline(q)) ++q;                 // then any line breaks
        return q;
    }
    std::size_t n = 0, after_newline = 0;
    for (; cls(pos + n) == kSpace; ++n) {
        if (newline(pos + n)) after_newline = pos + n + 1;
    }
    if (after_newline != 0) return after_newline;  // whitespace up to the last line break
    if (n > 1 && pos + n < end) return pos + n - 1;
    return pos + std::max<std::size_t>(n, 1);
}

inline void pass_gpt2(const Text& t, std::size_t begin, std::size_t end, Pieces& out) {
    for (std::size_t p = begin; p < end;) {
        const std::size_t q = gpt2_word_end(t, p, end);
        out.push_back(q - p);
        p = q;
    }
}

inline void pass_llama3(const Text& t, std::size_t begin, std::size_t end, Pieces& out) {
    for (std::size_t p = begin; p < end;) {
        const std::size_t q = llama3_word_end(t, p, end);
        out.push_back(q - p);
        p = q;
    }
}

// \p{N}: every digit becomes a piece of its own (SmolLM2).
inline void pass_each_digit(const Text& t, std::size_t begin, std::size_t end, Pieces& out) {
    for (std::size_t p = begin; p < end;) {
        std::size_t q = p + 1;
        if (t.cl[p] != kNumber) {
            while (q < end && t.cl[q] != kNumber) ++q;
        }
        out.push_back(q - p);
        p = q;
    }
}

// Cuts a piece into alternating runs of characters inside and outside a set.
template <bool (*in_set)(const Text&, std::size_t)>
inline void pass_runs(const Text& t, std::size_t begin, std::size_t end, Pieces& out) {
    for (std::size_t p = begin; p < end;) {
        const bool in = in_set(t, p);
        std::size_t q = p + 1;
        while (q < end && in_set(t, q) == in) ++q;
        out.push_back(q - p);
        p = q;
    }
}

// [\p{P}$+<=>^~|]: punctuation, and the ASCII symbols other than the backtick.
inline bool is_punct_or_sign(const Text& t, std::size_t i) {
    const std::uint32_t c = t.cp[i];
    return t.cl[i] == kPunct || c == '$' || c == '+' || c == '<' || c == '=' || c == '>' ||
           c == '^' || c == '~' || c == '|';
}

inline bool is_number(const Text& t, std::size_t i) { return t.cl[i] == kNumber; }

// [0-9][0-9][0-9]: the first three ASCII digits in a row become a piece, then the next three...
inline void pass_digit_triples(const Text& t, std::size_t begin, std::size_t end, Pieces& out) {
    const auto digit = [&](std::size_t i) { return t.cp[i] >= '0' && t.cp[i] <= '9'; };
    std::size_t rest = begin;
    for (std::size_t p = begin; p + 3 <= end;) {
        if (digit(p) && digit(p + 1) && digit(p + 2)) {
            if (p > rest) out.push_back(p - rest);
            out.push_back(3);
            p += 3;
            rest = p;
        } else {
            ++p;
        }
    }
    if (end > rest) out.push_back(end - rest);
}

}  // namespace detail

struct Tokenizer::Scratch {
    std::vector<std::uint32_t> cps;       // code points of the text being encoded
    std::vector<std::uint8_t> cls;        // their classes
    detail::Pieces pieces, spare;         // words, as lengths in code points
    std::string word;                     // the current word, in the vocabulary's spelling
    struct Symbol {
        std::uint32_t begin, size;        // the bytes of word this symbol covers
        std::int32_t prev, next;          // neighbouring live symbols, -1 at either end
    };
    struct Candidate {                    // a merge that may apply to two neighbours
        std::int32_t rank, left, right;
        std::uint32_t left_size, right_size;  // sizes when queued; changed means stale
    };
    std::vector<Symbol> symbols;
    std::vector<Candidate> queue;         // a heap: lowest rank first, then leftmost
};

inline Tokenizer::Tokenizer(const Vocab& v) {
    const auto fail = [](const std::string& what) { throw std::runtime_error("tokenizer: " + what); };
    if (v.model != "gpt2") {
        fail("unsupported tokenizer.ggml.model '" + v.model + "' (only \"gpt2\", byte-level BPE, is supported)");
    }
    if (v.pre == "smollm") {
        rules_ = Rules::smollm;
    } else if (v.pre == "llama-bpe") {
        rules_ = Rules::llama3;
        whole_word_first_ = true;
    } else if (v.pre == "default" || v.pre.empty()) {
        rules_ = Rules::gpt2_default;
    } else {
        fail("unsupported tokenizer.ggml.pre '" + v.pre + "' (supported: smollm, llama-bpe, default)");
    }
    const std::size_t n = v.tokens.size(), n_merges = v.merges.size();
    std::size_t token_bytes = 0, merge_bytes = 0;
    for (const std::string_view t : v.tokens) token_bytes += t.size();
    for (const std::string_view m : v.merges) merge_bytes += m.size();
    if (n == 0) fail("tokenizer.ggml.tokens is empty");
    if (n >= (1u << 30) || n_merges >= (1u << 30) || token_bytes + n * 20 >= (1u << 31) || merge_bytes >= (1u << 31)) {
        fail("vocabulary too large");
    }
    if (!v.token_type.empty() && v.token_type.size() < n) {
        fail("tokenizer.ggml.token_type has " + std::to_string(v.token_type.size()) + " entries for " +
             std::to_string(n) + " tokens");
    }

    // Token texts, findable by text. llama.cpp renames an empty entry to "[EMPTY_<id>]".
    tokens_.reserve(n, token_bytes);
    for (std::size_t i = 0; i < n; ++i) {
        if (v.tokens[i].empty()) {
            tokens_.add("[EMPTY_" + std::to_string(i) + "]");
        } else {
            tokens_.add(v.tokens[i]);
        }
    }
    tokens_.start_index();
    for (std::int32_t i = 0; i < tokens_.size(); ++i) {
        const std::int32_t same = tokens_.insert(i);
        if (same >= 0) {
            fail("tokens " + std::to_string(same) + " and " + std::to_string(i) + " have the same text '" +
                 std::string(tokens_[i]) + "'");
        }
    }

    // Attributes, then the special tokens: types 2, 3 and 4, matched as text, longest first.
    // Ties are left in whatever order std::sort leaves them, which is what llama.cpp does;
    // with the same standard library the order is the same.
    std::vector<std::uint8_t> attr(n, detail::kNormal);
    if (!v.token_type.empty()) {
        for (std::size_t i = 0; i < n; ++i) attr[i] = detail::attributes(v.token_type[i]);
    }
    for (const std::string_view marker : detail::kEndMarkers) {
        const std::int32_t id = tokens_.find(marker);
        if (id >= 0) attr[static_cast<std::size_t>(id)] |= detail::kControl;
    }
    for (std::size_t i = 0; i < n; ++i) {
        if (attr[i] & (detail::kUnknown | detail::kControl | detail::kUserDefined)) {
            specials_.push_back(static_cast<std::int32_t>(i));
        }
    }
    std::sort(specials_.begin(), specials_.end(),
              [&](std::int32_t a, std::int32_t b) { return tokens_[a].size() > tokens_[b].size(); });

    // What decode() returns for each token.
    pieces_.reserve(token_bytes);
    piece_begin_.reserve(n + 1);
    piece_begin_.push_back(0);
    for (std::size_t i = 0; i < n; ++i) {
        const std::string_view text = tokens_[static_cast<std::int32_t>(i)];
        const std::uint8_t a = attr[i];
        if (a & (detail::kUnknown | detail::kControl)) {
            // printed as nothing
        } else if (a & detail::kUserDefined) {
            pieces_ += text;
        } else if (a & detail::kNormal) {
            for (std::size_t j = 0; j < text.size();) {  // undo the byte-to-character map
                const std::uint32_t c = detail::next_code_point(text, j);
                const int b = detail::char_to_byte(c);
                if (b >= 0) {
                    pieces_ += static_cast<char>(b);
                    continue;
                }
                std::string utf8;  // a character that stands for no byte: llama.cpp prints this
                detail::append_utf8(utf8, c);
                pieces_ += "[UNK_BYTE_0x";
                for (const char ch : utf8) {
                    pieces_ += "0123456789abcdef"[static_cast<std::uint8_t>(ch) >> 4];
                    pieces_ += "0123456789abcdef"[static_cast<std::uint8_t>(ch) & 15];
                }
                pieces_ += text;
                pieces_ += ']';
            }
        } else if (a & detail::kByte) {
            const auto hex = [](char ch) {
                return ch >= '0' && ch <= '9' ? ch - '0' : ch >= 'A' && ch <= 'F' ? ch - 'A' + 10
                                                         : ch >= 'a' && ch <= 'f' ? ch - 'a' + 10 : -1;
            };
            if (text.size() < 5 || text.substr(0, 3) != "<0x" || hex(text[3]) < 0 || hex(text[4]) < 0) {
                fail("token " + std::to_string(i) + " has type 6 (byte) but is not spelled <0xHH>: '" +
                     std::string(text) + "'");
            }
            pieces_ += static_cast<char>(hex(text[3]) * 16 + hex(text[4]));
        }
        piece_begin_.push_back(static_cast<std::uint32_t>(pieces_.size()));
    }

    // Merges, findable by their text "left right" (rank = position in the list). llama.cpp
    // cuts an entry at the first space after its first byte; as a symbol never contains a
    // raw space, an entry matches a pair of symbols exactly when it equals left + " " + right.
    // An entry with no such space never matches; a repeated entry keeps its first rank.
    merges_.reserve(n_merges, merge_bytes);
    for (const std::string_view m : v.merges) merges_.add(m);
    merges_.start_index();
    for (std::int32_t r = 0; r < merges_.size(); ++r) merges_.insert(r);

    // The last resort for a symbol that is no token: one token per byte, spelled as that
    // raw byte, where the vocabulary has one.
    for (int b = 0; b < 256; ++b) {
        const char raw = static_cast<char>(b);
        byte_token_[b] = tokens_.find(std::string_view(&raw, 1));
    }
}

inline std::string_view Tokenizer::decode(std::int32_t id) const {
    if (id < 0 || id >= tokens_.size()) {
        throw std::runtime_error("tokenizer: token id " + std::to_string(id) + " is out of range (the vocabulary has " +
                                 std::to_string(tokens_.size()) + " tokens)");
    }
    const auto i = static_cast<std::size_t>(id);
    return std::string_view(pieces_).substr(piece_begin_[i], piece_begin_[i + 1] - piece_begin_[i]);
}

inline std::vector<std::int32_t> Tokenizer::encode(std::string_view text) const {
    std::vector<std::int32_t> out;
    if (text.empty()) return out;

    // Step 1: cut out special tokens, longest first. Each part is a token, or plain text (-1).
    struct Part {
        std::size_t begin, end;
        std::int32_t id;
    };
    std::vector<Part> parts{{0, text.size(), -1}}, next;
    for (const std::int32_t id : specials_) {
        const std::string_view name = tokens_[id];
        if (text.find(name) == std::string_view::npos) continue;
        next.clear();
        for (const Part& p : parts) {
            if (p.id >= 0) {
                next.push_back(p);
                continue;
            }
            const std::string_view upto = text.substr(0, p.end);
            std::size_t pos = p.begin;
            for (std::size_t hit; (hit = upto.find(name, pos)) != std::string_view::npos; pos = hit + name.size()) {
                if (hit > pos) next.push_back({pos, hit, -1});
                next.push_back({hit, hit + name.size(), id});
            }
            if (pos < p.end) next.push_back({pos, p.end, -1});
        }
        parts.swap(next);
    }

    // Steps 2 and 3 on each plain-text part.
    Scratch s;
    for (const Part& p : parts) {
        if (p.id >= 0) {
            out.push_back(p.id);
        } else {
            encode_plain(text.substr(p.begin, p.end - p.begin), s, out);
        }
    }
    return out;
}

inline void Tokenizer::encode_plain(std::string_view text, Scratch& s, std::vector<std::int32_t>& out) const {
    s.cps.clear();
    s.cls.clear();
    for (std::size_t i = 0; i < text.size();) {
        const std::uint32_t c = detail::next_code_point(text, i);
        s.cps.push_back(c);
        s.cls.push_back(detail::char_class(c));
    }
    const detail::Text t{s.cps.data(), s.cls.data()};

    // Step 2: cut into words.
    s.pieces.assign(1, s.cps.size());
    switch (rules_) {
        case Rules::smollm:
            detail::refine(t, s.pieces, s.spare, detail::pass_each_digit);
            detail::refine(t, s.pieces, s.spare, detail::pass_gpt2);
            break;
        case Rules::llama3:
            detail::refine(t, s.pieces, s.spare, detail::pass_llama3);
            break;
        case Rules::gpt2_default:
            detail::refine(t, s.pieces, s.spare, detail::pass_runs<detail::is_punct_or_sign>);
            detail::refine(t, s.pieces, s.spare, detail::pass_gpt2);
            detail::refine(t, s.pieces, s.spare, detail::pass_runs<detail::is_number>);
            detail::refine(t, s.pieces, s.spare, detail::pass_digit_triples);
            break;
    }

    // Step 3: spell each word in the vocabulary's alphabet, then merge.
    std::size_t begin = 0;
    std::string utf8;
    for (const std::size_t n : s.pieces) {
        s.word.clear();
        for (std::size_t i = begin; i < begin + n; ++i) {
            utf8.clear();
            detail::append_utf8(utf8, s.cps[i]);
            for (const char ch : utf8) detail::append_utf8(s.word, detail::byte_to_char(static_cast<std::uint8_t>(ch)));
        }
        encode_word(s, out);
        begin += n;
    }
}

inline void Tokenizer::encode_word(Scratch& s, std::vector<std::int32_t>& out) const {
    const std::string_view word = s.word;
    if (whole_word_first_) {
        const std::int32_t id = tokens_.find(word);
        if (id >= 0) {
            out.push_back(id);
            return;
        }
    }

    // One symbol per character (each stands for one byte) to start with.
    auto& sym = s.symbols;
    sym.clear();
    for (std::uint32_t at = 0; at < word.size();) {
        const std::uint32_t size = static_cast<std::uint8_t>(word[at]) < 0x80 ? 1 : 2;
        const auto k = static_cast<std::int32_t>(sym.size());
        sym.push_back({at, size, k - 1, at + size < word.size() ? k + 1 : -1});
        at += size;
    }
    const auto text_of = [&](const Scratch::Symbol& x) { return word.substr(x.begin, x.size); };

    // Repeatedly apply the lowest-ranked merge among neighbouring symbols (leftmost on a tie).
    auto& queue = s.queue;
    queue.clear();
    const auto later = [](const Scratch::Candidate& a, const Scratch::Candidate& b) {
        return a.rank > b.rank || (a.rank == b.rank && a.left > b.left);
    };
    const auto consider = [&](std::int32_t left, std::int32_t right) {
        if (left < 0 || right < 0) return;
        const Scratch::Symbol& l = sym[static_cast<std::size_t>(left)];
        const Scratch::Symbol& r = sym[static_cast<std::size_t>(right)];
        const std::int32_t rank = merges_.find(text_of(l), " ", text_of(r));
        if (rank < 0) return;
        queue.push_back({rank, left, right, l.size, r.size});
        std::push_heap(queue.begin(), queue.end(), later);
    };
    for (std::int32_t k = 1; k < static_cast<std::int32_t>(sym.size()); ++k) consider(k - 1, k);
    while (!queue.empty()) {
        std::pop_heap(queue.begin(), queue.end(), later);
        const Scratch::Candidate c = queue.back();
        queue.pop_back();
        Scratch::Symbol& l = sym[static_cast<std::size_t>(c.left)];
        Scratch::Symbol& r = sym[static_cast<std::size_t>(c.right)];
        if (l.size != c.left_size || r.size != c.right_size) continue;  // stale: one of them changed
        l.size += r.size;
        r.size = 0;
        l.next = r.next;
        if (r.next >= 0) sym[static_cast<std::size_t>(r.next)].prev = c.left;
        consider(l.prev, c.left);
        consider(c.left, l.next);
    }

    // Each remaining symbol is a token. One that is not (only possible with incomplete
    // vocabularies) falls back to single-byte tokens, the way llama.cpp does it.
    for (std::int32_t k = 0; k >= 0; k = sym[static_cast<std::size_t>(k)].next) {
        const std::string_view piece = text_of(sym[static_cast<std::size_t>(k)]);
        const std::int32_t id = tokens_.find(piece);
        if (id >= 0) {
            out.push_back(id);
            continue;
        }
        for (const char ch : piece) {
            const std::int32_t b = byte_token_[static_cast<std::uint8_t>(ch)];
            if (b >= 0) out.push_back(b);
        }
    }
}

}  // namespace tokenizer

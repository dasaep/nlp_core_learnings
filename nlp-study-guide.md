# Comprehensive Study Guide: NLP Fundamentals
## From Tokens to Transformers

## Table of Contents

1. [The Fundamental Challenge](#1-the-fundamental-challenge)
2. [Tokenization: Breaking Down Text](#2-tokenization-breaking-down-text)
   - 2.1 [Why Tokenize?](#21-why-tokenize)
   - 2.2 [Tokenization Approaches](#22-tokenization-approaches)
   - 2.3 [Modern Approach: Subword Tokenization](#23-modern-approach-subword-tokenization)
3. [From Tokens to Meaning: Embeddings](#3-from-tokens-to-meaning-embeddings)
   - 3.1 [The Token ID Problem](#31-the-token-id-problem)
   - 3.2 [Word Embeddings: The Solution](#32-word-embeddings-the-solution)
   - 3.3 [Learning Embeddings: The Distributional Hypothesis](#33-learning-embeddings-the-distributional-hypothesis)
4. [The Context Problem & Solution](#4-the-context-problem--solution)
   - 4.1 [Static Embedding Limitations](#41-static-embedding-limitations)
   - 4.2 [Contextual Embeddings via Self-Attention](#42-contextual-embeddings-via-self-attention)
   - 4.3 [Multi-Head Attention](#43-multi-head-attention)
5. [Positional Encodings: Preserving Order](#5-positional-encodings-preserving-order)
   - 5.1 [The Position Problem](#51-the-position-problem)
   - 5.2 [Solution: Add Position Information](#52-solution-add-position-information)
   - 5.3 [Sine/Cosine Encodings](#53-sinecosine-encodings)
6. [Complete Pipeline Example](#6-complete-pipeline-example)
7. [Applications Enabled](#7-applications-enabled)
   - 7.1 [Question Answering](#71-question-answering)
   - 7.2 [Translation](#72-translation)
   - 7.3 [Text Generation](#73-text-generation)
   - 7.4 [Coreference Resolution](#74-coreference-resolution)
8. [Advanced Topics: Beyond Basic Positional Encodings](#8-advanced-topics-beyond-basic-positional-encodings)
   - 8.1 [Limitations of Additive Positional Encodings](#81-limitations-of-additive-positional-encodings)
   - 8.2 [Rotary Position Embeddings (RoPE)](#82-rotary-position-embeddings-rope)
   - 8.3 [Other Modern Approaches](#83-other-modern-approaches)
9. [Key Takeaways](#9-key-takeaways)
10. [Study Tips](#10-study-tips)
11. [Quick Reference Formulas](#11-quick-reference-formulas)

---

## 1. The Fundamental Challenge

**Core Problem**: Computers process numbers, humans use language. We need to bridge this gap.

**Solution Pipeline**:
```
Text → Tokens → Token IDs → Embeddings → Contextual Embeddings → Applications
```

---

## 2. Tokenization: Breaking Down Text

### 2.1 Why Tokenize?
- **Goal**: Convert text into processable units
- **Challenge**: Balance between granularity and vocabulary size

### 2.2 Tokenization Approaches

| Approach | Example | Pros | Cons |
|----------|---------|------|------|
| Character | "cat" → ['c','a','t'] | Small vocab (~100) | Too granular, long sequences |
| Word | "cats run" → ['cats','run'] | Intuitive | Huge vocab, can't handle new words |
| Subword | "unhappy" → ['un','happy'] | Balanced, handles new words | Less intuitive |

### 2.3 Modern Approach: Subword Tokenization
- **Algorithm**: Byte-Pair Encoding (BPE)
- **Process**: Find most frequent character pairs, merge iteratively
- **Result**: ~30,000-50,000 token vocabulary

**Example Tokenizations**:
- "understanding" → ["under", "stand", "ing"]
- "cryptocurrency" → ["crypto", "currency"]
- "pre-processing" → ["pre", "-", "process", "ing"]

---

## 3. From Tokens to Meaning: Embeddings

### 3.1 The Token ID Problem
```
Simple Mapping:
"cat" → 42
"dog" → 137
"democracy" → 2,945
```
**Problem**: Distance between numbers is meaningless! (137-42 = 95 tells us nothing about cat-dog relationship)

### 3.2 Word Embeddings: The Solution

**Concept**: Represent each token as a dense vector where similar words have similar vectors.

```
Simplified 4D Example:
"cat"    → [0.2, 0.9, 0.1, 0.3]  (furry, pet, small, friendly)
"dog"    → [0.3, 0.8, 0.2, 0.5]  (furry, pet, medium, friendly)
"tiger"  → [0.4, 0.1, 0.9, 0.2]  (furry, wild, large, dangerous)
```

**Key Properties**:
- Similar words cluster together in vector space
- Vector arithmetic captures relationships: king - man + woman ≈ queen
- Typically 256-1024 dimensions in practice

### 3.3 Learning Embeddings: The Distributional Hypothesis

**Core Insight**: "You shall know a word by the company it keeps" - Words appearing in similar contexts have similar meanings.

**Word2Vec Training**:
1. **Skip-gram**: Given "cat" → predict context ["the", "___", "sat", "on"]
2. **CBOW**: Given context ["the", "___", "sat"] → predict "cat"

**Result**: Words that can fill the same blanks get similar embeddings.

---

## 4. The Context Problem & Solution

### 4.1 Static Embedding Limitations

**Problem Example**:
- "I went to the **bank** to deposit money" (financial institution)
- "The river **bank** was muddy" (geographical feature)
- Same word, different meanings, but Word2Vec gives one embedding!

### 4.2 Contextual Embeddings via Self-Attention

**Solution**: Let each word look at its context and create a context-specific embedding.

**Self-Attention Mechanism**:
```
Sentence: "The cat sat on the mat"

For word "cat":
1. Compute attention scores with all words
2. High attention to relevant words ("sat", "mat")
3. Create new embedding combining information
```

**Mathematical Intuition**:
- Query (Q): "What am I looking for?"
- Key (K): "What information do I have?"
- Value (V): "What information do I provide?"
- Attention = softmax(QK^T)V

### 4.3 Multi-Head Attention

**Concept**: Run multiple attention mechanisms in parallel, each learning different relationships.

**Example Heads**:
- **Head 1**: Grammatical relations (subject-verb)
- **Head 2**: Semantic similarity (cat-animal)
- **Head 3**: Coreference (it-cat)
- **Head 4**: Sequential patterns (first-next)

**Final Output**: Concatenate all heads → richer representation

---

## 5. Positional Encodings: Preserving Order

### 5.1 The Position Problem

**Without positions**: "dog bites man" = "man bites dog" (attention is order-agnostic!)

### 5.2 Solution: Add Position Information

```
Final Embedding = Word Embedding + Positional Encoding

"cat" at position 2:
Word: [0.2, 0.9, 0.1, ...]
Pos2: [0.1, -0.3, 0.7, ...]
Final: [0.3, 0.6, 0.8, ...]
```

### 5.3 Sine/Cosine Encodings

**Formula**:
```
PE(pos, 2i) = sin(pos/10000^(2i/d))
PE(pos, 2i+1) = cos(pos/10000^(2i/d))
```

**Understanding 'd' in the Formula**:
- **d** = dimension of embeddings (512, 768, 1024, etc.)
- **Critical role**: Normalizes frequency range across different model sizes

**Without 'd' normalization** (just 10000^i):
- d=256: frequencies range 1 → 10000^128 (impossibly large!)
- d=512: frequencies range 1 → 10000^256 (astronomical!)

**With 'd' normalization** (10000^(2i/d)):
- d=256: frequencies range 1 → 10000 ✓
- d=512: frequencies range 1 → 10000 ✓
- d=1024: frequencies range 1 → 10000 ✓

**Frequency Distribution Example** (d=768):
- i=0: 10000^(0/768) = 1 (changes every position)
- i=192: 10000^(384/768) = 10000^0.5 = 100 (changes every ~100 positions)
- i=384: 10000^(768/768) = 10000 (barely changes across sequence)

**Why Base 10000?**
- Determines maximum sequence length
- Base 100 → repeats every ~100 tokens
- Base 10000 → unique positions up to ~10,000 tokens
- Prevents positional patterns from repeating in typical sequences

**Why Sine/Cosine?**
1. Periodic functions create patterns
2. Relative positions can be learned: PE(pos+k) = f(PE(pos))
3. Multiple frequencies capture different scales:
   - High freq (i=0): Local patterns (adjacent words)
   - Medium freq (i=d/4): Sentence-level patterns
   - Low freq (i=d/2): Document-level patterns

---

## 6. Complete Pipeline Example

**Input**: "The bank provides loans"

**Step 1 - Tokenization**:
→ ["The", "bank", "prov", "ides", "lo", "ans"]

**Step 2 - Token IDs**:
→ [101, 3024, 1892, 2367, 1234, 3672]

**Step 3 - Static Embeddings**:
→ Each ID mapped to base vector

**Step 4 - Add Positional Encodings**:
→ Each embedding modified by its position

**Step 5 - Self-Attention**:
→ "bank" attends to "provides", "loans"
→ Creates financial context embedding

**Step 6 - Multi-Head Processing**:
→ Multiple relationship types captured
→ Rich contextual representation

**Output**: Context-aware embeddings ready for tasks!

---

## 7. Applications Enabled

### 7.1 Question Answering
- Contextual embeddings encode entity types
- "What did he swing?" → "bat" knows it's equipment

### 7.2 Translation
- Polysemy resolved through context
- "bank" (financial) → "banco" vs "bank" (river) → "orilla"

### 7.3 Text Generation
- Rich embeddings guide appropriate continuations
- Context maintained through conversation

### 7.4 Coreference Resolution
- "it", "they", "that" linked to antecedents through attention

---

## 8. Advanced Topics: Beyond Basic Positional Encodings

### 8.1 Limitations of Additive Positional Encodings

**The Cross-Term Problem**:

When computing attention with additive encodings:
```
(word1_emb + pos1) · (word2_emb + pos2)
= word1_emb·word2_emb   ✓ (semantic similarity)
+ word1_emb·pos2        ❌ (meaningless cross-term)
+ pos1·word2_emb        ❌ (meaningless cross-term)  
+ pos1·pos2             ✓ (position relationship)
```

**Problem**: Cross-terms mix semantic meaning with arbitrary positions, creating unwanted interactions.

### 8.2 Rotary Position Embeddings (RoPE)

**Core Idea**: Instead of adding position information, rotate embeddings in vector space based on position.

**How it Works**:
1. Each position corresponds to a rotation angle
2. Word embeddings are rotated by position-dependent angles
3. Relative positions captured by relative rotation angles

**Example in 2D**:
```
"cat" original: [0.8, 0.6]
Position 2 (rotate by 2θ): [0.2, 0.98]
Position 5 (rotate by 5θ): [-0.3, 0.95]
```

**Key Advantages**:

1. **Translation Invariance**: 
   - "cat" and "sat" 1 position apart
   - Relative rotation = θ regardless of absolute positions
   - Pattern preserved whether at positions 2,3 or 102,103

2. **Clean Attention Computation**:
   ```
   Attention = |vec1| × |vec2| × cos(semantic_angle + position_difference)
   ```
   - No meaningless cross-terms
   - Semantic and positional aspects cleanly combined

3. **Extrapolation**:
   - Can handle sequences longer than training
   - Rotation patterns naturally extend

**Comparison**:

| Aspect | Additive PE | RoPE |
|--------|-------------|------|
| Implementation | embedding + position | rotate(embedding, position) |
| Cross-terms | Yes (problematic) | No (clean) |
| Translation invariant | No | Yes |
| Long sequences | Limited by base | Better extrapolation |
| Computational cost | Simple addition | Rotation operations |

### 8.3 Other Modern Approaches

- **Learned Positional Embeddings**: Train position vectors as parameters
- **Relative Position Bias**: Add bias terms based on relative positions
- **ALiBi**: Linear bias based on distance between positions

Each addresses specific limitations of the original sine/cosine approach while maintaining the core goal: helping models understand word order and relationships.

---

## 9. Key Takeaways

1. **Tokenization** breaks text into processable subword units
2. **Static embeddings** capture basic word meanings as vectors
3. **Self-attention** creates context-specific embeddings
4. **Multi-head attention** captures multiple relationship types
5. **Positional encodings** preserve word order information
6. **Together**: These components enable transformers to understand and generate human-like text

---

## 9. Key Takeaways

1. **Tokenization** breaks text into processable subword units
2. **Static embeddings** capture basic word meanings as vectors
3. **Self-attention** creates context-specific embeddings
4. **Multi-head attention** captures multiple relationship types
5. **Positional encodings** preserve word order information
6. **The 'd' parameter** normalizes frequency ranges across model sizes
7. **Base 10000** enables encoding of long sequences without repetition
8. **RoPE** solves cross-term problems through rotation instead of addition
9. **Together**: These components enable transformers to understand and generate human-like text

---

## 10. Study Tips

1. **Understand the progression**: Tokens → IDs → Static → Contextual
2. **Focus on the "why"**: Each component solves a specific limitation
3. **Practice examples**: Work through sentences manually
4. **Visualize**: Draw attention patterns for simple sentences
5. **Connect concepts**: See how each builds on the previous
6. **Trace improvements**: Understand how RoPE improves on additive PE

---

## 11. Quick Reference Formulas

**Attention Score**:
```
Attention(Q,K,V) = softmax(QK^T/√d)V
```

**Multi-Head**:
```
MultiHead = Concat(head₁, head₂, ..., headₕ)W°
```

**Positional Encoding**:
```
PE(pos,2i) = sin(pos/10000^(2i/d))
PE(pos,2i+1) = cos(pos/10000^(2i/d))
```
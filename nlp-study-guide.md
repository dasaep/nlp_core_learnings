# Comprehensive Study Guide: NLP Fundamentals
## From Tokens to Transformers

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

**Why Sine/Cosine?**
1. Periodic functions create patterns
2. Relative positions can be learned: PE(pos+k) = f(PE(pos))
3. Multiple frequencies capture different scales:
   - High freq (i=0): Local patterns
   - Low freq (i=large): Long-range dependencies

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

## 8. Key Takeaways

1. **Tokenization** breaks text into processable subword units
2. **Static embeddings** capture basic word meanings as vectors
3. **Self-attention** creates context-specific embeddings
4. **Multi-head attention** captures multiple relationship types
5. **Positional encodings** preserve word order information
6. **Together**: These components enable transformers to understand and generate human-like text

---

## 9. Study Tips

1. **Understand the progression**: Tokens → IDs → Static → Contextual
2. **Focus on the "why"**: Each component solves a specific limitation
3. **Practice examples**: Work through sentences manually
4. **Visualize**: Draw attention patterns for simple sentences
5. **Connect concepts**: See how each builds on the previous

---

## 10. Quick Reference Formulas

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
# References

## Main paper (defines the problem)

1. C. Woesle, A. A. Ojo, M. H. Ur Rasool, T. Chaturvedi, and P. K. Atrey,
   "A Systematic Literature Review of Hallucinations in Large Language Models,"
   *IEEE Access*, vol. 13, 2025. IEEE Xplore document 11132297 (open access).
   (Author list per IEEE Xplore record — verify on the final version of the paper.)

## Supporting papers (methods and datasets)

2. J. Li et al., "HaluEval: A Large-Scale Hallucination Evaluation Benchmark for
   Large Language Models," in *Proc. EMNLP*, 2023.
3. C. Niu et al., "RAGTruth: A Hallucination Corpus for Developing Trustworthy
   Retrieval-Augmented Language Models," 2024.
4. J. Devlin et al., "BERT: Pre-training of Deep Bidirectional Transformers for
   Language Understanding," in *Proc. NAACL-HLT*, 2019. (Encoder backbone family
   for the NLI verifier.)
5. Y. Liu, M. Ott, et al., "RoBERTa: A Robustly Optimized BERT Pretraining
   Approach," arXiv:1907.11692, 2019. (MNLI training recipe family used by
   DeBERTa-MNLI checkpoints.)
6. A. P. B. Veysehet al. — DeBERTa: "DeBERTa: Decoding-enhanced BERT with
   Disentangled Attention," in *Proc. ICLR*, 2021. (Architecture of the
   verification model `MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli`.)
7. A. Robertson and H. Zaragoza, "The Probabilistic Relevance Framework: BM25 and
   Beyond," *Foundations and Trends in Information Retrieval*, 2009. (BM25 retriever.)
8. N. Reimers and I. Gurevych, "Sentence-BERT: Sentence Embeddings using Siamese
   BERT-Networks," in *Proc. EMNLP*, 2019. (Dense retriever embeddings.)
9. T. Dettmers et al., "QLoRA: Efficient Finetuning of Quantized LLMs," in *Proc.
   NeurIPS*, 2023. (4-bit quantization enabling laptop-GPU generation.)
10. C.-Y. Lin, "ROUGE: A Package for Automatic Evaluation of Summaries," 2004.
    (Baseline metric shown to miss hallucinations.)

## How to cite this project

```bibtex
@misc{ragveritas2026,
  title  = {RAG-Veritas: A Modular, Claim-Level Hallucination Detection and
            Verification Framework for RAG Systems},
  note   = {Academic project; main paper: Woesle et al., IEEE Access, vol. 13, 2025},
  year   = {2026}
}
```

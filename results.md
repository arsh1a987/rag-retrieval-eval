| Pipeline | Recall@1 | Recall@5 | Recall@10 | MRR@10 | nDCG@10 | ms/query |
|---|---:|---:|---:|---:|---:|---:|
| Dense (bge-small) | 0.565 | 0.763 | 0.836 | 0.676 | 0.708 | 11 |
| Dense top-20 + cross-encoder | 0.559 | 0.754 | 0.828 | 0.669 | 0.702 | 459 |
| Dense top-50 + cross-encoder | 0.549 | 0.751 | 0.814 | 0.662 | 0.693 | 1019 |

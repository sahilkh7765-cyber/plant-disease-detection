| Metric | Old (38 classes) | New (39 classes) |
|---|---|---|
| Leaf test accuracy (8,146 images, 38 classes) | 99.69% | 99.55% |
| Leaf macro F1 (38 classes) | 0.9947 | 0.9921 |
| Leaves predicted 'Not a leaf' (false reject) | 0.00% | 0.00% |
| Leaves with top-1 < 0.70 (warning shown) | 0.28% | 0.41% |
| Held-out negatives predicted 'Not a leaf' | 0.00% | 99.20% |
| Held-out negatives with top-1 < 0.70 | 67.40% | 0.20% |
| Held-out negatives rejected or warned (either) | 67.40% | 99.40% |
| Held-out negatives confidently called a crop (>= 0.70) | 32.60% | 0.60% |

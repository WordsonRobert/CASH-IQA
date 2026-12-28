# Licences and third-party material

| Part of this repository | Licence |
|---|---|
| Code (`*.py`, `*.sh`, `config.yaml`) | MIT, see [`LICENSE`](LICENSE) |
| Results, tables, figures and documentation (`results/`, `figures/`, `01_feature_extraction/results/`, `*.md`), except the third-party values listed below | CC BY 4.0, see [`LICENSE-CC-BY-4.0.txt`](LICENSE-CC-BY-4.0.txt) |
| `features/*/meta.csv`: image names and subjective scores | Not ours. Terms of each dataset, below |
| `03_analysis/published_baselines.csv`: published numbers | Facts from the cited papers |

No dataset images, no encoder weights, no third-party code and no extracted features are included.

## Datasets

`features/{dataset}/meta.csv` lists the image keys and the subjective scores as released by the dataset authors
(column `score`), so that the statistics can be recomputed without downloading the images. The column `q` is
derived from it (`q = -score` for CSIQ, `q = score` otherwise). Please obtain the datasets from their authors and
cite them.

| Dataset | Terms stated by the authors | Citation |
|---|---|---|
| KADID-10k | Images under the Pixabay licence; no separate terms found for the scores | Lin, Hosu, Saupe, *KADID-10k: A Large-scale Artificially Distorted IQA Database*, QoMEX 2019 |
| KonIQ-10k | CC BY 4.0 | Hosu, Lin, Sziranyi, Saupe, *KonIQ-10k*, IEEE TIP 29, 2020 |
| TID2013 | Educational and research use; notice below | Ponomarenko et al., *Image database TID2013: Peculiarities, results and perspectives*, Signal Processing: Image Communication 30, 2015 |
| LIVE In the Wild Challenge | Free use and redistribution with the notice below | Ghadiyaram, Bovik, *Massive Online Crowdsourced Study of Subjective and Objective Picture Quality*, IEEE TIP 25(1), 2016 |
| CSIQ | No licence stated | Larson, Chandler, *Most apparent distortion*, J. Electronic Imaging 19(1), 2010 |
| SPAQ | No licence stated | Fang, Zhu, Zeng, Ma, Wang, *Perceptual Quality Assessment of Smartphone Photography*, CVPR 2020 |

If you hold rights in one of these datasets and want its scores removed, please open an issue.

### TID2013 notice

Authors: N. Ponomarenko, L. Jin, O. Ieremeiev, V. Lukin, K. Egiazarian, J. Astola, B. Vozel, K. Chehdi, M. Carli,
F. Battisti, C.-C. Jay Kuo.

```
Permission to use, copy, or modify this database and its documentation
for educational and research purposes only and without fee is hereby
granted, provided that this copyright notice and the original authors'
names appear on all copies and supporting documentation. This database
shall not be modified without first obtaining permission of the authors. 
The authors make no representations about the suitability of this 
database for any purpose. It is provided "as is" without express
or implied warranty.
```

### LIVE In the Wild Image Quality Challenge Database notice

```
-----------COPYRIGHT NOTICE STARTS WITH THIS LINE------------
Copyright (c) 2015 The University of Texas at Austin
All rights reserved.

Permission is hereby granted, without written agreement and without
license or royalty fees, to use, copy, modify, and distribute this
database (the images, the results and the source files) and its 
documentation for any purpose, provided that the copyright 
notice in its entirety appear in all copies of this 
database, and the original source of this database, Laboratory for 
Image and Video Engineering (LIVE, http://live.ece.utexas.edu) at the 
University of Texas at Austin (UT Austin, http://www.utexas.edu), 
is acknowledged in any publication that reports research using this database.
The database is to be cited in the bibliography as:

D. Ghadiyaram and A.C. Bovik, "Massive Online Crowdsourced Study of Subjective and Objective Picture Quality," IEEE Transactions on Image Processing, accepted.

D. Ghadiyaram and A.C. Bovik, "LIVE In the Wild Image Quality Challenge Database," Online: http://live.ece.utexas.edu/research/ChallengeDB/index.html, 2015.

IN NO EVENT SHALL THE UNIVERSITY OF TEXAS AT AUSTIN BE LIABLE TO ANY PARTY FOR DIRECT, INDIRECT, SPECIAL, INCIDENTAL, OR CONSEQUENTIAL DAMAGES ARISING OUT OF THE USE OF THIS DATABASE AND ITS DOCUMENTATION, EVEN IF THE UNIVERSITY OF TEXAS AT AUSTIN HAS BEEN ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.

THE UNIVERSITY OF TEXAS AT AUSTIN SPECIFICALLY DISCLAIMS ANY WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE IMPLIED WARRANTIES OF
MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE. THE DATABASE PROVIDED HEREUNDER IS ON AN "AS IS" BASIS, AND THE UNIVERSITY OF
TEXAS AT AUSTIN HAS NO OBLIGATION TO PROVIDE MAINTENANCE, SUPPORT, UPDATES, ENHANCEMENTS, OR MODIFICATIONS.

-----------COPYRIGHT NOTICE ENDS WITH THIS LINE------------
```

## Encoders

The weights are downloaded by the user and keep their own licences.

| Encoder | Licence of the official release |
|---|---|
| ARNIQA | Apache-2.0 |
| CONTRIQUE | none stated |
| ResNet-50 (torchvision, ImageNet-1k V1) | BSD-3-Clause code; the weights may carry terms of the training data |
| DINOv2 ViT-L/14 | Apache-2.0 |
| CLIP ViT-L/14 | MIT |
| MAE ViT-L/16 | CC BY-NC 4.0 (non-commercial) |

Because of MAE, a pipeline that uses all six encoders is limited to non-commercial use.

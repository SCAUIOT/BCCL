
# BCCL

**Official implementation for the paper "Cloud-Edge Collaborative Continual Learning in Smart Livestock Monitoring".**

**Authors:** Zusheng Zhang, Zhenhua Ye, Ling Yin, Yinjie Kuang, Sumin Zhang, Rongjin Jiang

## Overview

Long-term livestock monitoring faces challenges caused by changes in data distribution associated with animal growth, illumination variations, and changing farm conditions. These changes may degrade the performance of object detection models deployed at the edge. Updating deployed models using newly collected video data also incurs communication and computational costs.

To address these challenges, we propose Behaviour-aware Cloud-Edge Continual Learning (BCCL), a framework for long-term livestock monitoring.

BCCL consists of three main components:

- **Behaviour-aware sample selection:** Identifies informative video frames based on prediction confidence and pig behavioural activity, reducing redundant data transmission.
- **Cloud-side continual learning:** Combines teacher-generated pseudo-labels with replay of labelled data from the original training domain to support model adaptation while mitigating catastrophic forgetting.
- **model management and deployment:** Uses scene fingerprints to retrieve suitable historical models for initialization and employs confidence-based candidate model screening to inform deployment decisions.

## Framework

The overall architecture of BCCL is illustrated below.

![BCCL Framework](show/fig2.png)

## Qualitative Results

Representative pig detection results are presented under four monitoring conditions: Day, Night, Feeding, and Light.

The detected behaviours include standing (red), lying (green), and eating (blue).

### Day and Night

| Day | Night |
|:---:|:---:|
| ![Day](show/T2_Day_20250718154900.png) | ![Night](show/T2_Night_20250718232138.png) |

### Feeding and Light

| Feeding | Light |
|:---:|:---:|
| ![Feeding](show/T2_Feeding_20250718184814.png) | ![Light](show/T2_Light_20250718201646.png) |

## Dataset

The experimental data were collected from an operational commercial pig farm in Guangdong, China.

The experiments use 36 selected video sequences covering three pig growth stages (T1, T2, and T3). Each growth stage includes four representative monitoring conditions: Day, Night, Feeding, and Light.

Model performance was evaluated using a separate offline evaluation dataset consisting of 2,400 manually annotated images from video segments not used for continual learning.

### Data Availability

A representative subset of the image data and corresponding annotations used in this study is provided in this repository. Due to repository storage limitations, the complete image dataset and annotations are not included. The original video data are not publicly available due to data-sharing restrictions associated with the commercial pig farm.

For inquiries regarding data access, please contact the second author:

**Contact:** Zhenhua Ye (yezhenhua@stu.scau.edu.cn)

## Experimental Results

Across 12 monitoring scenarios, BCCL achieves the following average performance:

| Metric | Result |
|---|---:|
| mAP50 | 74.26% |
| BehAcc@50 | 91.79% |
| mAP50 improvement over baseline | +5.81 percentage points |

Compared with the All Frames strategy, the proposed Behaviour-aware sample selection achieves:

- **85.67% reduction** in data transmission.
- **3.99 percentage points improvement** in average mAP50.

## Code

The repository is intended to provide the core implementation of BCCL, including Behaviour-aware sample selection, cloud-side continual learning, and history-aware deployment.

For installation instructions, experiment configurations, and execution commands, please refer to the [Cloud-Edge Experiment Guide](code/cloud_edge/README.md).

## Citation

If you find this work useful, please consider citing our paper:

**Cloud-Edge Collaborative Continual Learning in Smart Livestock Monitoring**

The complete citation information will be added after publication.

## Contact

For questions regarding the code, dataset, or paper, please contact:

**Zhenhua Ye**  
South China Agricultural University  
Email: yezhenhua@stu.scau.edu.cn


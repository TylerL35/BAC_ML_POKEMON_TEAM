**Computer Vision Model for Trading Card Condition Assessment, and Evaluating Listings for Online Arbitrage**

The trading card industry is powered by a massive online marketplace. Card values fluctuate rapidly based on game metas, tournament results, hype, and macroeconomic shifts. Visual condition criteria (centering, surface scratches, edge wear) are also a key driver of card value. 

	Because of this pricing uncertainty, we hypothesize that many online card listings are mispriced, especially for cards that are not graded by a recognized grading authority (forcing sellers and buyers to independently speculate on card condition).

We propose using ML to evaluate online card listing images and pricing data for online arbitrage. By conducting an independent evaluation of visual factors (like card wear and centering), and by leveraging live market data, we hope to be able to identify mispricing and perform online arbitrage.

**Research Questions:**

* Grading systems like PSA assign cards to discrete categories, which may hide meaningful variation within a single grade. Can a more granular, self-administered evaluation scale detect subtle value differences that standard discrete grades fail to capture?  
* How accurately can a model estimate card condition from seller-provided listing photos, given variation in lighting, angle, and image quality?  
* Can condition estimates derived from listing photos, combined with live market prices, identify mispriced listings that remain profitable after fees, shipping, and grading costs?

**Potential Plan**

1. Data ingestion  
   1. Use visual model to grade card condition  
   2. Extract listing metadata  
      1. Shipping cost, Title, Seller, etc  
   3. Pull market history information for items that match description  
      1. Recent sale, spreads, sell-time  
2. Pricing model  
   1. Outputs self evaluated fair market value of listing, expected liquidation time  
3. Decision model  
   1. Decides if its a good or bad opportunity for arbitrage

**Key Issues:** 

* How do we ensure quality of image?  
  * How do we standardize image formatting?  
* What specific card collection are we doing?  
  * One piece?  
  * Multiple?

**Related papers:**

**Computer Vision Related:**  
["Holistically-Nested Edge Detection" (Xie & Tu, 2015 / IEEE ICCV)](https://ieeexplore.ieee.org/document/7410521)

["A Review of Deep Learning Methods for Metal Surface Defect Detection" (Qin et al.)](https://onlinelibrary.wiley.com/doi/10.1002/srin.202501060?utm_medium=article&utm_source=researchgate.net)

["Focal Loss for Dense Object Detection" (Lin et al., 2017 / IEEE ICCV)](https://ieeexplore.ieee.org/document/8237586)

**Pricing:**  
[A multimodal deep learning framework for integrating visual, textual and categorical features in retail price estimation](https://www.sciencedirect.com/science/article/pii/S2590005625001924)

**Data Pipeline:**  
Formatting:

- For card listing images, corners are detected and stretched to meet input aspect ratio standards  
- Laplacian variance is used to detect blur  
- 

Design a system that removes unnecessary noises in the pixels:

Quantitative factors:

- Centering  
- Edge wear   
- Corner sharpness  
- Surface condition  
  - Scratches  
  - Dents  
  - Print dots, print lines  
- Other  
  - Water damage  
  - Tearsl  
  - whitening 

Computer Vision ML Core Architecture:

1st part of the model:

- OpenCV for card detection, flattening, and the measured features in 3b.  
- DINOv2 \+ FAISS to identify cards against the official scans.  
- Anomalib PatchCore trained on near-perfect cards for defect heatmaps.  
- Label about 500 cards using the heatmaps, then train YOLO11 segmentation.  
- LightGBM to turn the card vector into a continuous grade.

CSV Storing respective scores for each defect type

Compare with pristine: get a total defect score

Pricing ML Core Architecture:

Decision Engine:

Frontend/GUI:

APIs needed:  
Card listings on eBay with prices and images: [https\://sold-comps.com/](https://sold-comps.com/)

- Free tier is 100 requests a month  
- starter is 2000 requests per month for 9 dollars

Pokemon Card information and market information (Free): [https\://tcgdex.dev/](https://tcgdex.dev/)  
PSA’s API (Free): [https\://www\.psacard.com/publicapi](https://www.psacard.com/publicapi)

Testing: 

| Active listings \+ photos | eBay Browse API | Free developer account. Search by keyword \+ category, then fetch each item for full details. |
| :---- | :---- | :---- |

Training: 

| Card reference (every S\&V card: set, number, rarity, clean scan) | [https\://tcgdex.dev](https://tcgdex.dev)  | Free API key. Pull each set once and store it. This is your master card list. |
| :---- | :---- | :---- |

Sold price: 

| Sold prices (raw and graded) | Not eBay’s API. | A third-party price source |
| :---- | :---- | :---- |

| Data | Label comes from | Use |
| ----- | ----- | ----- |
| eBay listings of **PSA-graded/non graded** S\&V cards | PSA grade via cert lookup | **Train \+ test** (split them) |
| PSA’s official scans of those certs | Same PSA grade | **Train only**: clean, high-quality examples |
| eBay listings of **raw** cards | Your team’s rubric labels | **Train \+ test** (split them) |
| Unlabeled eBay raw listings | None | Building the quality gate and straightening step; pool to label from |


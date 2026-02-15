# Dataset
## Image data
You can download the "Tarot Cards and Crystal Ball (large angular extent)" dataset from http://lightfield.stanford.edu/lfs.html.  
It contains 289 views of a scene. We used it to produce 3 datasets of varying image amounts:  
- FewImages: 5x5 grid (25 views)
- MidImages: 9x9 grid (81 views)
- LotsImages: 17x17 grid (289 views)  
For the smaller datasets, the full angular resolution was used, meaning that the corner images and center image of the 17x17 grid remained the corner images and center image and all other images were selected evenly spaced.

## Provided data
We provide three correspondence sets for each image dataset in their respective directories:  
- LowCorr: 50 correspondences
- MidCorr: 125 correspondences
- HighCorr: 200 correspondences
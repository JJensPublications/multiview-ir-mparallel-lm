# Code
This code performs image rectification for 2 or more aligned cameras.  
It is based on Vincent Nozick's work (see Reference) but modified to not only rectify vertically but also horizontally as to align onto an object plane.  
The goal for this repository is, to add CUDA support to the Levenberg-Marquardt implementation.  
We achieved this by moving every piece of LM-Logic onto the GPU except for the high level control structure.  

# Reference
@Article{nozick_AT_2013,
	author = "Vincent Nozick",
	title = "Camera array image rectification and calibration for stereoscopic and autostereoscopic displays",
	journal = "annals of telecommunications",
	month = "July",
	year = "2013",
	pages = "581--596",
	volume = "68",
	number = "11",
	abstract = "This paper presents an image rectification method for an arbitrary number of views with aligned camera center. This paper also describes how to extend this method to easily perform a robust camera calibration. These two techniques can be used for stereoscopic rendering to enhance the perception comfort or for depth from stereo. In this paper, we first expose why epipolar geometry is not suited to solve this problem. Second, we propose a nonlinear method that includes all the images in the rectification process. Then, we detail how to extract the rectification parameters to provide a quasi-Euclidean camera calibration. Our method only requires point correspondences between the views and can handle images with different resolutions. The tests show that it is robust to noise and to sparse point correspondences among the views."
}


# Dependencies
This code was tested on windows. There should technically be no reason why it should not work on Linux given all dependencies but you might run into issues  
To run (and compile) this program, you will need:
* cmake
* OpenCV 3.0+ (with contrib modules and nonfree modules enabled, see below)
* Eigen 3.0+ (see below)
* CUDA
make sure to install.
You might also need to update CMakeLists.txt with the paths for eigen and opencv

# Instructions
## Installing dependencies (required)


## Downloading the dataset (optional)


## Compiling (required)


## Usage
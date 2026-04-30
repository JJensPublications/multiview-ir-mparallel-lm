# Code
This code performs image rectification for 2 or more aligned cameras.  
It is based on Vincent Nozick's work (see [References](#references)) but modified to not only rectify vertically but also horizontally as to align onto an object plane.  
The goal for this repository is, to add CUDA support to the Levenberg-Marquardt implementation.  
We achieved this by moving every piece of LM-Logic onto the GPU except for the high level control structure.  

# References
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

The codebase has elements of the (private) pmpp [cuda-demos](https://gitlab.mi.hdm-stuttgart.de/radicke/pmpp) repository by Stefan Radicke


# Dependencies
This code was tested on Windows 11. There should technically be no reason why it should not work on Linux given all dependencies but you might run into issues. The instructions given here will be for Windows, Linux equivalents do exist.  
To run (and compile) this program, you will need:
* cmake
* OpenCV 3.0+ (with contrib modules and nonfree modules enabled, see [Installing dependencies](#installing-dependencies))
* Eigen 3.0+ (see [Installing dependencies](#installing-dependencies))
* CUDA (we used V13.0.88)
make sure to install all dependencies.
You might also need to update CMakeLists.txt with the paths for eigen and opencv and have them in PATH.

# Instructions
## General
Please read the instructions carefully.  
If you run into questions, feel free to contact me:  
[jj047@hdm-stuttgart.de](mailto:jj047@hdm-stuttgart.de)

## Installing dependencies
### OpenCV
OpenCV should be installed by compiling it yourself.  
Download the source code for both, general OpenCV and contrib modules:  
https://github.com/opencv/opencv
https://github.com/opencv/opencv_contrib

Continue in the terminal:  
Navigate into opencv sourcecode with `cd opencv` and create a "build" directory with `mkdir build`. Navigate into it: `cd build`.  
Prepare using cmake: `cmake -DOPENCV_EXTRA_MODULES_PATH=<PATH_TO_CONTRIB_MODULES> -DOPENCV_ENABLE_NONFREE=ON ..`. Note: PATH_TO_CONTRIB_MODULES needs to be replaced with the path to the opencv-contrib sourcecode's "modules" directory.  
Build: `cmake --build . --target INSTALL --config Release --parallel`  
The files required for the implementation will be in the `install` directory (`build/install` from opencv root). You can either leave them there or move them somewhere else.  

Go into `CMakeLists.txt` of this repository and replace the path in line 27 `set(OpenCV_DIR "C:/OpenCV/")` with the path to your opencv-install directory.  
On Windows you will also need to add the opencv-`x64\vc17\bin` directory to your PATH to run the program.

### Eigen
Download Eigen 3.4.1 from https://gitlab.com/libeigen/eigen/-/releases.  
Extract the contents and open a terminal in the eigen-3.4.1 directory.  
Create a "build" directory with `mkdir build`. Navigate into it: `cd build`.  
Run `cmake .. -DCMAKE_INSTALL_PREFIX="<EIGEN3PATH>"`, replacing `EIGEN3PATH` with the path were you want eigen3 to live.  
Now run `cmake --build . --config Release --target INSTALL`. Eigen3 is now installed in your `EIGEN3PATH`.  

Finally replace the path in line 87 of `CMakeLists.txt` (by default `C:/Program Files (x86)/Eigen3/include/eigen3` with your `EIGEN3PATH/include/eigen3`.  


## Downloading the dataset (optional)
You can find more information on this in the `datasets` directory of this repository.

## Compiling
### Configuring
Youc an configure which parts of the algorithm should be parallelized, if any at all.  
Edit `src/MultiRectification.hpp` and remove/comment out `#define USE_PARALLEL_LM` to run the CPU implementation of the Levenberg-Marquardt algorithm.  
Edit `src/ParallelLM.h` and remove/comment out `#define CUDA_LM_HOMOGRAPHIES`, `#define CUDA_LM_JACOBI`, and `#define CUDA_LM_SOLVE` to only enable GPU error calculations.  
Please also read the comments next to the different defines for further information.

### Actually compiling
In this repository create a "build" directory with `mkdir build`. Navigate into it: `cd build`.  
Run `cmake ..` (`cmake -DFULL_CPU_JACOBIAN=OFF ..` if you want the old way of CPU-Jacobian).  
Now run `cmake --build . --config Release` (`config --DEBUG` causes significant slowdowns). You will see warnings.
You should see ` imageRectification.vcxproj -> <SOMEPATH>\multiview-ir-parallel-lm\build\Release\imageRectification.exe`

## Usage
### Preparing the data
Place all images in a directory. Note, that they should be ordered in some way. We recommend row-major sorting with increasing numerical filenames of somekind (e.g. `IMG_XXXX.jpeg`).  
In case you already have file correspondences (see [Output explained](#output-explained)), place the .list files in the directory as well. The filenames do not have to match, just the numerical order.  
In case you only need to transform the pictures and already have a `homographies`-file (see [Output explained](#output-explained)), place it in the directory. It will be detected and used.

### Running the program
Whilst the program has ways of running without command line arguments, we recommend using them.  
First, create an output directory. Now do a run:  
Normal run: `imageRectification.exe <INPUT_PATH> <OUTPUT_PATH>`  
The program will now try to rectify your images.

In case you want to define an area for the SURF generator, run the program like this:  
`imageRectification.exe <INPUT_PATH> <OUTPUT_PATH> [DX,DY,DW,DH]` where DX,DY,DW and DH need to be integers and define X,Y positions and width and height of a rectangle in fractions.  
E.g.: `[3,3,3,3]` places a rectangle a third of the width and height at a third of the x and y coordinates, so in the center.

### Output explained
The output consists of four filetypes:
- `.jpg`-files -> Your rectified images
- `homographies`-file -> The homographies calculated by the program
- `.list`-files -> The correspondences found by SURF/used from the input files
- `log.txt` -> The log of the run

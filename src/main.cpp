#include <iostream>
#include <vector>

#include <opencv2/core/core.hpp>
#include <opencv2/imgproc/imgproc.hpp>
#include <opencv2/highgui/highgui.hpp>

#include <filesystem>
#include <fstream>
#include <Eigen/Dense>

#include "StringEnumerator.hpp"
#include "PointCorrespondenceHandler.hpp"
#include "MultiRectification.hpp"
#include "HomographyHandler.hpp"
#include "SurfGenerator.hpp"

#include "utils.h"
#include "ParallelLM.h"

#define SURF_LIMIT 125

// Set to false for testing purposes. In case of bugs: Turn on.
const bool verboseLM = false;

namespace fs = std::filesystem;

int main(int argc, char ** argv)
{
    Timer totalTimer;
    totalTimer.Reset();

    HomographyHandler homographyHandler;
    std::string inputPath = "../input/";
    std::string outputPath = "./";
    std::vector<int> roiParams;

    // Use args
    if (argc >= 3) {
        inputPath = argv[1];
        if (!inputPath.empty() && inputPath.back() != '/' && inputPath.back() != '\\') inputPath += "/";
        outputPath = argv[2];
        if (!outputPath.empty() && outputPath.back() != '/' && outputPath.back() != '\\') outputPath += "/";
        
        if (argc >= 4) {
            std::string arg(argv[3]);
            if (arg.front() != '[' || arg.back() != ']') {
                throw std::invalid_argument("ROI argument must be in the format [DX,DY,DW,DH]");
            }
            std::string inner = arg.substr(1, arg.size() - 2);
            std::stringstream ss(inner);
            std::string token;

            while (std::getline(ss, token, ',')) {
                roiParams.push_back(std::stoi(token));
            }

            if (roiParams.size() != 4) {
                throw std::invalid_argument("ROI argument must contain exactly 4 integers");
            }
        }
    } else {
        std::cout << "Usage: " << argv[0] << " <inputPath> <outputPath>" << std::endl;
        return 1;
    }

    LOG::InitializeLogFile(outputPath);
    CUDA::Initialize();

    std::cout << "Input path: " << inputPath << std::endl;
    std::cout << "Output path: " << outputPath << std::endl;

    std::cout << "Checking for homographies: " << inputPath + "homographies" << std::endl;
    std::vector<Eigen::Matrix3d> H = homographyHandler.loadHomographies(inputPath + "homographies");            // rectifying homographies

    // vector of images
    std::vector<cv::Mat> images;
    std::vector<Eigen::MatrixXd> correspondences;

    std::vector<std::string> imageFiles;
    std::vector<std::string> listFiles;

    // First, gather image files and list files
    for (const auto& entry : fs::directory_iterator(inputPath)) {
        if (!entry.is_regular_file()) continue;

        std::string path = entry.path().string();
        std::string ext = entry.path().extension().string();

        if (ext == ".jpg" || ext == ".jpeg" || ext == ".JPG") {
            imageFiles.push_back(path);
        } else if (ext == ".list") {
            listFiles.push_back(path);
        }
    }

    // Sort the files so imageFiles[i] corresponds to listFiles[i] if naming is consistent
    std::sort(imageFiles.begin(), imageFiles.end());
    std::sort(listFiles.begin(), listFiles.end());

    for (size_t i = 0; i < imageFiles.size(); ++i) {
        std::cout << "Loading image: " << imageFiles[i] << std::endl;
        cv::Mat img = cv::imread(imageFiles[i]);
        images.push_back(img);
    }

    if (listFiles.size() == imageFiles.size()) {
        for (const auto& listFile : listFiles) {
            std::cout << "Loading points from: " << listFile << std::endl;
            correspondences.push_back(load_point_correspondences(listFile));
        }
        std::cout << "Loaded " << correspondences.size() << " correspondence sets from list files." << std::endl;
    } else if (!listFiles.empty()) {
        std::cerr << "Warning: Mismatch between number of list files (" << listFiles.size() 
                  << ") and image files (" << imageFiles.size() << "). Ignoring list files." << std::endl;
    }

    // get image size
    std::vector<std::pair<uint,uint>> imageSize;
    for(const auto & im : images)
        imageSize.push_back(std::pair<uint,uint>(im.cols, im.rows)); // (width, height)
    if(verboseLM) for(uint i=0; i < imageSize.size(); ++i) std::cout << "   image " << i << " : " << imageSize[i].first << " x " << imageSize[i].second << std::endl;

    if(H.empty()) {
        if (correspondences.empty()) {
            // Get SurfPoints
            std::cout << "Find Surf-Points ..." << std::endl;
            SurfGenerator surferboi;
            if (!roiParams.empty()) {
                correspondences = surferboi.CreateSurfPoints(images, surferboi.computeROI(imageSize[0].first, imageSize[0].second, roiParams), SURF_LIMIT);
            }
            else {
                correspondences = surferboi.CreateSurfPoints(images, cv::Rect(), SURF_LIMIT);
            }
        }

        // load (or compute by yourself) point correspondences
        if(verboseLM) for(const auto &vec_list : correspondences) std::cout << "----- nb points: " << vec_list.rows() << std::endl << vec_list << std::endl << std::endl;

        // Save correspondences
        for(size_t i=0; i<correspondences.size(); ++i) {
             save_point_correspondences(stringEnumerator(outputPath + "points_", i, 3, ".list"), correspondences[i]);
        }

        // image rectification
        std::cout << correspondences[0].rows() << " correspondences" << std::endl;
        std::cout << "rectification computation ..." << std::endl;
        const uint referenceImage = images.size()/2; // center image is better, but any other image is fine
        MultiRectification multi(correspondences,imageSize,referenceImage);
        std::vector<Eigen::Matrix<double,3,4>> P;  // projection matrices
        
        std::cout << "minimize ..." << std::endl;
        multi.minimize(H,P,300000,verboseLM);

        // show result
        if(verboseLM) for(const auto &h: H) std::cout << "Homography:\n" << h << std::endl << std::endl;
        if(verboseLM) for(const auto &p: P) std::cout << "P :\n" << p << std::endl << std::endl;
        homographyHandler.saveHomographies(H, outputPath + "homographies");
    }
    else {
        std::cout << "Found stored homographies" << std::endl;
    }
    std::cout << "apply homographies ..." << std::endl;
    
    // apply homographies
    for(uint im=0; im<images.size(); ++im){
        // convert homography from Eigen to OpenCV
        cv::Mat Hocv(3,3,CV_64F);
        for(uint i=0; i<3; ++i)
            for(uint j=0; j<3; ++j)
                Hocv.at<double>(i,j) = H[im](i,j);

#if 1 // optional (center final image in a bigger frame -> big black borders, good for cropping in later)
        const int scaleFactor = 2;
        cv::Mat centerTranslation = (cv::Mat_<double>(3,3) << 1, 0, 0.5*scaleFactor*images[im].cols/2, 0, 1, 0.5*scaleFactor*images[im].rows/2, 0 , 0, 1);
        Hocv = centerTranslation * Hocv;
        cv::warpPerspective(images[im], images[im], Hocv, images[im].size()*scaleFactor);
#else // Normal size, small black borders
        cv::warpPerspective(images[im], images[im], Hocv, images[im].size() );
        //cv::imshow(stringEnumerator("image", im, 2), images[im]);
        cv::imwrite(stringEnumerator(outputPath + "imageRes_", im, 2,".jpg"),images[im]);
#endif
    }
#if 1 // Crop in to just the overlapping part of the pictures. Some pictures will probably still have some black borders 
    std::vector<cv::Mat> masks(images.size());
    // Convert to grayscale and threshold to find valid (non-black) area
    for(uint im=0; im<images.size(); ++im){
        cv::Mat gray, mask;
        cv::cvtColor(images[im], gray, cv::COLOR_BGR2GRAY);
        cv::threshold(gray, mask, 1, 255, cv::THRESH_BINARY);
        masks[im] = mask;
    }

    cv::Mat commonMask = masks[0].clone();
    for (size_t i = 1; i < masks.size(); ++i) {
        cv::bitwise_and(commonMask, masks[i], commonMask);
    }
    cv::Rect commonRect = cv::boundingRect(commonMask);

    for (uint im = 0; im < images.size(); ++im) {
        cv::Mat cropped = images[im](commonRect).clone();
        cv::imwrite(stringEnumerator(outputPath + "imageRes_", im, 3,".jpg"), cropped);
    }
#endif
    log_msg("{}", totalTimer.ToString("Total processing time"));
    cv::waitKey(1000);

    return 0;
}   

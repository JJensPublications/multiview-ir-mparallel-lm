#ifndef SurfGenerator_h
#define SurfGenerator_h

#include <vector>
#include <filesystem>
#include <fstream>
#include <Eigen/Dense>

#include "opencv2/core.hpp"
#include "opencv2/highgui.hpp"
#include "opencv2/features2d.hpp"
#include "opencv2/xfeatures2d.hpp"
#include <opencv2/imgproc.hpp>

class SurfGenerator {
public:
    std::vector<Eigen::MatrixXd> CreateSurfPoints(std::vector<cv::Mat> images, cv::Rect roi = cv::Rect(), int maxPoints = -1);

    cv::Rect computeROI(int imgWidth, int imgHeight, const std::vector<int>& roiParams);
};

#endif

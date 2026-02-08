#include "SurfGenerator.hpp"

#include <map>
#include <numeric>
#include <vector>
#include <set>
#include <iostream>
#include <Eigen/Dense>
#include "utils.h"

#include "opencv2/core.hpp"
#include "opencv2/features2d.hpp"
#include "opencv2/xfeatures2d.hpp"
#include "opencv2/calib3d.hpp"
#include <opencv2/imgproc.hpp>

std::vector<Eigen::MatrixXd> SurfGenerator::CreateSurfPoints(std::vector<cv::Mat> images, cv::Rect roi, int maxPoints) {
    std::vector<Eigen::MatrixXd> result;
    int numImages = static_cast<int>(images.size());
    if (numImages < 2) return result;

    // --- SURF parameters similar to MATLAB defaults ---
    int minHessian = 50;       // lower threshold to detect more features
    int nOctaves = 15;           // same as MATLAB default
    int nOctaveLayers = 4;
    bool extended = false;      // 64-dim descriptors like MATLAB
    bool upright = false;

    cv::Ptr<cv::xfeatures2d::SURF> detector = cv::xfeatures2d::SURF::create(
        minHessian, nOctaves, nOctaveLayers, extended, upright
    );

    // --- Detect keypoints and descriptors ---
    std::vector<std::vector<cv::KeyPoint>> keypoints(numImages);
    std::vector<cv::Mat> descriptors(numImages);

	cv::Mat mask(images[0].size(), CV_8UC1, cv::Scalar(255));
	if (!roi.empty()) {
		mask.setTo(0);
		mask(roi).setTo(255);
	}

    for (int i = 0; i < numImages; ++i) {
        cv::Mat gray;
        if (images[i].channels() > 1) {
            cv::cvtColor(images[i], gray, cv::COLOR_BGR2GRAY);
        } else {
            gray = images[i];
        }

	    detector->detectAndCompute(gray, mask, keypoints[i], descriptors[i]);

        // Convert to CV_32F for FLANN
        if (descriptors[i].type() != CV_32F) {
            descriptors[i].convertTo(descriptors[i], CV_32F);
        }
    }

    int refIdx = numImages / 2;

    // --- Matcher (FLANN) ---
    cv::Ptr<cv::DescriptorMatcher> matcher = cv::DescriptorMatcher::create(cv::DescriptorMatcher::FLANNBASED);

    // --- Initialize common index list (start with all reference keypoints) ---
    std::vector<int> commonIdx(keypoints[refIdx].size());
    std::iota(commonIdx.begin(), commonIdx.end(), 0);

    // Track total distance for each reference keypoint to find "best" matches
    std::vector<float> totalDistances(keypoints[refIdx].size(), 0.0f);

    // Store mapping reference index -> index in other images
    std::vector<std::map<int, int>> matchMaps(numImages);
    for (int idx : commonIdx) {
        matchMaps[refIdx][idx] = idx;
    }

    log_msg("Now find matches");

    // --- Iteratively refine matches across all images ---
    for (int i = 0; i < numImages; ++i) {
        if (i == refIdx) continue;

        // Match reference to current image
        std::vector<std::vector<cv::DMatch>> knnMatches;
        matcher->knnMatch(descriptors[refIdx], descriptors[i], knnMatches, 2);

        // Lowe's ratio test
        std::vector<cv::DMatch> goodMatches;
        for (auto &m : knnMatches) {
            if (m.size() == 2 && m[0].distance < 0.85f * m[1].distance) {
                goodMatches.push_back(m[0]);
            }
        }

        // Enforce uniqueness (trainIdx must be unique)
        std::sort(goodMatches.begin(), goodMatches.end(),
            [](const cv::DMatch &a, const cv::DMatch &b) {
                return a.distance < b.distance;
            }
        );
        std::set<int> usedTrainIdx;
        std::vector<cv::DMatch> uniqueMatches;
        for (auto &m : goodMatches) {
            if (usedTrainIdx.find(m.trainIdx) == usedTrainIdx.end()) {
                uniqueMatches.push_back(m);
                usedTrainIdx.insert(m.trainIdx);
            }
        }
        goodMatches.swap(uniqueMatches);

        // Collect matched points for RANSAC
        std::vector<cv::Point2f> ptsRef, ptsOther;
        for (auto &match : goodMatches) {
            ptsRef.push_back(keypoints[refIdx][match.queryIdx].pt);
            ptsOther.push_back(keypoints[i][match.trainIdx].pt);
        }

        if (ptsRef.size() < 3) {
            commonIdx.clear();
            break;
        }

        // RANSAC to remove outliers (affine)
        std::vector<unsigned char> inlierMask;
        cv::Mat affine = cv::estimateAffine2D(ptsRef, ptsOther, inlierMask, cv::RANSAC, 50.0); // threshold relaxed

        std::map<int, int> currentMap;
        for (size_t j = 0; j < goodMatches.size(); ++j) {
            if (inlierMask[j]) {
                currentMap[goodMatches[j].queryIdx] = goodMatches[j].trainIdx;
                totalDistances[goodMatches[j].queryIdx] += goodMatches[j].distance;
            }
        }

        // Update commonIdx to keep only consistent matches
        std::vector<int> newCommonIdx;
        for (int idx : commonIdx) {
            if (currentMap.find(idx) != currentMap.end()) {
                newCommonIdx.push_back(idx);
            }
        }
        commonIdx.swap(newCommonIdx);

        matchMaps[i] = std::move(currentMap);

        if (commonIdx.empty()) break;
    }

    // Sort by total distance and keep only the best matches if limit is set
    if (maxPoints > 0 && commonIdx.size() > static_cast<size_t>(maxPoints)) {
        std::sort(commonIdx.begin(), commonIdx.end(), [&](int a, int b) {
            return totalDistances[a] < totalDistances[b];
        });
        commonIdx.resize(maxPoints);
        std::cout << "Limited to " << maxPoints << " best correspondences." << std::endl;
    }

    // --- Final re-check pass for consistency like MATLAB ---
    for (int i = 0; i < numImages; ++i) {
        std::vector<cv::Point2f> points;
        for (int idx : commonIdx) {
            if (i == refIdx) {
                points.push_back(keypoints[refIdx][idx].pt);
            } else {
                auto it = matchMaps[i].find(idx);
                if (it != matchMaps[i].end()) {
                    points.push_back(keypoints[i][it->second].pt);
                }
            }
        }

        Eigen::MatrixXd mat(points.size(), 3);
        for (size_t j = 0; j < points.size(); ++j) {
            mat(j, 0) = points[j].x;
            mat(j, 1) = points[j].y;
            mat(j, 2) = 1.0;
        }
        result.push_back(mat);
    }

    return result;
}

cv::Rect SurfGenerator::computeROI(int imgWidth, int imgHeight, const std::vector<int>& roiParams) {
    int DX = roiParams[0];
    int DY = roiParams[1];
    int DW = roiParams[2];
    int DH = roiParams[3];

    int x = 0, y = 0, width = imgWidth, height = imgHeight;

    // Width
    if (DW > 0) {
        width = imgWidth / DW;
        x = (imgWidth - width) / 2;
    }

    // Height
    if (DH > 0) {
        height = imgHeight / DH;
        y = (imgHeight - height) / 2;
    }

    // DX and DY can optionally shift ROI from center
    if (DX > 0 && DW > 0) {
        x = imgWidth / DX;
    }
    if (DY > 0 && DH > 0) {
        y = imgHeight / DY;
    }

    // Clamp to image boundaries
    x = std::max(0, x);
    y = std::max(0, y);
    width = std::min(width, imgWidth - x);
    height = std::min(height, imgHeight - y);

    std::cout << cv::Rect(x, y, width, height) << std::endl;
    return cv::Rect(x, y, width, height);
}

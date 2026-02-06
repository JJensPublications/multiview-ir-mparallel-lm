#ifndef IMAGERECTIFICATION_POINTCORRESPONDENCEHANDLER_HPP
#define IMAGERECTIFICATION_POINTCORRESPONDENCEHANDLER_HPP

#include <vector>
#include <cstring>

#include <Eigen/Dense>

Eigen::MatrixXd load_point_correspondences(const std::string &filename);
void save_point_correspondences(const std::string &filename, const Eigen::MatrixXd &points);

#endif

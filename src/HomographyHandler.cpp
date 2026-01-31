#include "HomographyHandler.hpp"

#include <vector>
#include <filesystem>
#include <fstream>
#include <Eigen/Dense>

std::vector<Eigen::Matrix3d> HomographyHandler::loadHomographies(const std::string& filename) {
    std::ifstream in(filename);
    std::vector<Eigen::Matrix3d> H;
    if (!in.is_open()) {
        return H;
    }
    while (!in.eof()) {
        Eigen::Matrix3d h;
        for (int i = 0; i < 3; ++i)
            for (int j = 0; j < 3; ++j)
                in >> h(i, j);
        if(in) H.push_back(h);
    }
    in.close();
    return H;
}

void HomographyHandler::saveHomographies(const std::vector<Eigen::Matrix3d>& H, const std::string& filename) {
    std::ofstream out(filename);
    for (const auto& h : H) {
        for (int i = 0; i < 3; ++i)
            for (int j = 0; j < 3; ++j)
                out << h(i, j) << " ";
        out << "\n";
    }
    out.close();
}
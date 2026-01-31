#ifndef HomographyHandler_h
#define HomographyHandler_h

#include <vector>
#include <filesystem>
#include <fstream>
#include <Eigen/Dense>

class HomographyHandler {
public :

    std::vector<Eigen::Matrix3d> loadHomographies(const std::string& filename);
    void saveHomographies(const std::vector<Eigen::Matrix3d>& H, const std::string& filename);
};

#endif
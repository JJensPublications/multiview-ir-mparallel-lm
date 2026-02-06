#include <fstream>
#include <iostream>

#include "PointCorrespondenceHandler.hpp"

Eigen::MatrixXd load_point_correspondences(const std::string &filename){

    //open the file
    std::ifstream myfile;
    myfile.open(filename, std::ios::in | std::ios::binary);

    if(!myfile.is_open()){
        std::cerr << "error: can not open file: " << filename << std::endl;
        return Eigen::MatrixXd(0,3);
    }

    // read the vector size
    unsigned int nbPoints;
    myfile >> nbPoints;

    // Matrix containing the points
    Eigen::MatrixXd points(nbPoints,3);

    // load points
    for(size_t i=0; i<nbPoints; ++i){
        myfile >> points(i,0);
        myfile >> points(i,1);
        myfile >> points(i,2);
    }

    myfile.close();

    return points;
}

void save_point_correspondences(const std::string &filename, const Eigen::MatrixXd &points){
    std::ofstream myfile;
    myfile.open(filename, std::ios::out | std::ios::trunc);

    if(!myfile.is_open()){
        std::cerr << "error: can not open file: " << filename << std::endl;
        return;
    }

    myfile << points.rows() << "\n";

    for(int i=0; i<points.rows(); ++i){
        myfile << points(i,0) << " " << points(i,1) << " " << points(i,2) << "\n";
    }

    myfile.close();
}


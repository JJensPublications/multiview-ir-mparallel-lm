#include "utils.h"

std::ofstream LOG::LogFile;

void LOG::InitializeLogFile(const std::string& outputFolder)
{
    std::filesystem::create_directories(outputFolder);
    LogFile.open(outputFolder + "log.txt");
}

int RES::_cwd = 0;

RES::RES(const char* filename)
{
    if (_cwd == 0)
    {
        _cwd = std::filesystem::exists("generate_vscode_inputs.py") ? 1 : 2;
    }
    if (_cwd == 1)
    {
        cwd_filename = filename;
    }
    else if (_cwd == 2)
    {
        //cwd_filename = fmt::format("{}{}", "../../../../", filename);
    } 
}

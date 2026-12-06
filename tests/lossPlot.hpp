#pragma once

#include <cstdlib>
#include <fstream>
#include <iostream>

inline bool plotLossHistory(std::ofstream& history, int samples) {
    history.close();
    if (!history) {
        std::cerr << "Could not write the loss history to data.dat.\n";
        return false;
    }

    constexpr int maxPlotPoints = 1000;
    const int stride = 1 + (samples - 1) / maxPlotPoints;
    std::ofstream script("plot.gnu");
    script << "set terminal pngcairo enhanced font 'Arial,12' size 800,600\n"
           << "set output 'plot.png'\n"
           << "set title 'Loss per iteration'\n"
           << "set xlabel 'Iteration'\n"
           << "set ylabel 'Loss'\n"
           << "set grid\n"
           << "plot 'data.dat' every " << stride << " with lines title 'Loss'\n";
    script.close();

    if (!script || std::system("gnuplot plot.gnu") != 0) {
        std::cerr << "Could not plot the loss history. The raw values are in data.dat.\n";
    }
    return true;
}

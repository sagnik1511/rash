#pragma once

#include <algorithm>
#include <cmath>
#include <vector>

namespace rash::detail {

struct ResizeCoordinate {
    int first;
    int second;
    double fraction;
};

inline std::vector<ResizeCoordinate> resizeCoordinates(int source, int destination, bool nearest) {
    const double scale = static_cast<double>(source) / destination;
    std::vector<ResizeCoordinate> coordinates;
    coordinates.reserve(destination);
    for (int index = 0; index < destination; ++index) {
        const double point = std::clamp((index + 0.5) * scale - 0.5, 0.0, source - 1.0);
        if (nearest) {
            const int pixel = static_cast<int>(std::floor(point + 0.5));
            coordinates.push_back({pixel, pixel, 0.0});
        } else {
            const int first = static_cast<int>(std::floor(point));
            coordinates.push_back({first, std::min(first + 1, source - 1), point - first});
        }
    }
    return coordinates;
}

}  // namespace rash::detail

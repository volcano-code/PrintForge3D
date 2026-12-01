#include "printforge/geometry.hpp"

#include <cmath>
#include <cstdlib>
#include <iostream>
#include <stdexcept>

namespace {
// Unlike assert(), these checks remain active in Release builds with NDEBUG.
void require(bool condition, const char* message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

void require_close(double actual, double expected, const char* message) {
    require(std::isfinite(actual) && std::abs(actual - expected) < 1e-12, message);
}

template <typename Operation>
void require_invalid_argument(Operation operation, const char* message) {
    try {
        operation();
    } catch (const std::invalid_argument&) {
        return;
    }
    throw std::runtime_error(message);
}
}  // namespace

int main() {
    using printforge::Vec3;
    try {
        const std::vector<Vec3> points{{2, -4, 8}, {-3, 5, -1}, {1, 0, 2}};
        const auto box = printforge::bounds(points);
        require(box.valid, "nonempty cloud must have valid bounds");
        require(box.min.x == -3 && box.min.y == -4 && box.min.z == -1,
                "bounds must find minima on all axes");
        require(box.max.x == 2 && box.max.y == 5 && box.max.z == 8,
                "bounds must find maxima on all axes");
        require(!printforge::bounds({}).valid, "empty bounds must be invalid");

        require_close(printforge::squared_distance({-1, 2, -3}, {2, -2, -3}), 25.0,
                      "squared_distance must preserve all coordinate differences");
        require_close(printforge::point_cloud_rmse(points, points), 0.0,
                      "identical corresponding clouds must have zero RMSE");
        const std::vector<Vec3> source{{0, 0, 0}, {-1, 2, 3}};
        const std::vector<Vec3> target{{3, 4, 0}, {-1, 2, 6}};
        require_close(printforge::point_cloud_rmse(source, target), std::sqrt(17.0),
                      "RMSE must average squared distances before taking the root");

        require_invalid_argument(
            [&] { (void)printforge::point_cloud_rmse(points, {}); },
            "RMSE must reject an empty target");
        require_invalid_argument(
            [] { (void)printforge::point_cloud_rmse({}, {}); },
            "RMSE must reject two empty clouds");
        require_invalid_argument(
            [&] { (void)printforge::point_cloud_rmse(points, source); },
            "RMSE must reject unequal nonempty clouds");
    } catch (const std::exception& error) {
        std::cerr << "Geometry check failed: " << error.what() << '\n';
        return EXIT_FAILURE;
    }
    return EXIT_SUCCESS;
}

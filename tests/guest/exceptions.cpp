// C++ runtime: exceptions, containers, streams and virtual calls
#include <algorithm>
#include <iostream>
#include <map>
#include <memory>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

struct Shape {
    virtual ~Shape() = default;
    virtual double area() const = 0;
};
struct Square : Shape {
    double side;
    explicit Square(double s) : side(s) { if (s < 0) throw std::invalid_argument("negative side"); }
    double area() const override { return side * side; }
};

int main() {
    std::map<std::string, int> counts;
    std::istringstream words("a b a c b a");
    for (std::string word; words >> word;) counts[word]++;
    for (auto &[word, count] : counts) std::cout << word << count << ' ';
    std::cout << '\n';

    std::vector<std::unique_ptr<Shape>> shapes;
    try {
        for (double side : {1.0, 2.5, -1.0}) shapes.push_back(std::make_unique<Square>(side));
    } catch (const std::exception &e) {
        std::cout << "caught " << e.what() << " after " << shapes.size() << '\n';
    }
    std::cout << std::accumulate(shapes.begin(), shapes.end(), 0.0,
        [](double sum, auto &s) { return sum + s->area(); }) << '\n';

    std::vector<int> numbers(1000);
    std::iota(numbers.begin(), numbers.end(), 0);
    std::sort(numbers.begin(), numbers.end(), [](int a, int b) { return a % 37 != b % 37 ? a % 37 < b % 37 : a > b; });
    std::cout << numbers[0] << ' ' << numbers[500] << ' ' << numbers[999] << std::endl;
    return 3;
}

#include <iostream>
#include <thread>

#include "buffer.hpp"

int main() {
    BoundedBuffer<int> buffer(4);

    std::thread producer([&] {
        for (int i = 0; i < 10; ++i)
            buffer.push(i);
    });

    std::thread consumer([&] {
        for (int i = 0; i < 10; ++i)
            std::cout << "reçu " << buffer.pop() << '\n';
    });

    producer.join();
    consumer.join();
}

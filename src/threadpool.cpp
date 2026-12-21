#include "threadpool.hpp"

ThreadPool::ThreadPool(std::size_t n) {
    threads.reserve(n);
    for (std::size_t i = 0; i < n; ++i)
        threads.emplace_back(&ThreadPool::worker, this);
}

ThreadPool::~ThreadPool() {
    {
        std::lock_guard<std::mutex> lock(mtx);
        stop = true;
    }
    work_cv.notify_all();
    for (std::thread& t : threads)
        t.join();
}

void ThreadPool::schedule(std::function<void()> task)
{
    {
        std::lock_guard<std::mutex> lock(mtx);
        tasks.push(std::move(task));
    }
    work_cv.notify_one();
}

void ThreadPool::wait() {
    std::unique_lock<std::mutex> lock(mtx);
    done_cv.wait(lock, [this] { return tasks.empty() && active == 0; });
}

void ThreadPool::worker()
{
    while (true)
    {
        std::unique_lock<std::mutex> lock(mtx);
        work_cv.wait(lock, [this] { return !tasks.empty() || stop; });
        if (stop && tasks.empty()) return;
        ++active;
        auto task = std::move(tasks.front()); tasks.pop();
        lock.unlock();
        task();
        lock.lock();
        --active;
        if (tasks.empty() && active==0)
        {
            done_cv.notify_one();
        }
    }
}
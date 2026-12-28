#ifndef ILLUM_BACKGROUND_TASK_H
#define ILLUM_BACKGROUND_TASK_H

#include <future>
#include <system_error>
#include <utility>

namespace illum_deshadow {

template <typename Fn>
auto run_in_background(Fn fn) -> std::future<decltype(fn())> {
  try {
    return std::async(std::launch::async, fn);
  } catch (const std::system_error&) {
    return std::async(std::launch::deferred, std::move(fn));
  }
}

}  // namespace illum_deshadow

#endif  // ILLUM_BACKGROUND_TASK_H

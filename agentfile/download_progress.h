// -*- mode:c++;indent-tabs-mode:nil;c-basic-offset:4;coding:utf-8 -*-
// vi: set et ft=cpp ts=4 sts=4 sw=4 fenc=utf-8 :vi
//
// Copyright 2026 Mozilla.ai
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.
//
// Progress of the -hf downloads on stderr, for runs whose stdout is not a
// terminal: llama.cpp draws its own bar on stdout, and only on a terminal.
// Files already in the cache are not reported.
//

#pragma once

#include <cstdio>
#include <map>
#include <mutex>
#include <string>

#include "download.h"

#include "util.h"

namespace agentfile {

class DownloadProgress : public common_download_callback {
  public:
    // live: one line, rewritten in place (stderr is a terminal). Otherwise
    // one line per file, when its download starts.
    explicit DownloadProgress(bool live) : live_(live) {}

    void on_start(const common_download_progress &) override {}

    // Runs on the download threads, so each call takes the lock.
    void on_update(const common_download_progress &p) override {
        std::lock_guard<std::mutex> lock(mu_);
        auto [it, first] = files_.try_emplace(p.url);
        it->second.downloaded = p.downloaded;
        it->second.total = p.total;
        if (live_) {
            draw(/*force=*/first);
        } else if (first) {
            std::string size = p.total ? ", " + human(p.total) : "";
            std::fprintf(stderr, "%s[download: %s%s]%s\n", dim(),
                         name(p.url).c_str(), size.c_str(), dim_off());
        }
    }

    void on_done(const common_download_progress &p, bool ok) override {
        std::lock_guard<std::mutex> lock(mu_);
        auto it = files_.find(p.url);
        if (it == files_.end()) return; // in the cache: nothing was shown
        it->second.done = true;
        if (!live_) return;
        if (ok) {
            if (it->second.total) it->second.downloaded = it->second.total;
            draw(/*force=*/true);
        }
        // Every file done, or one failed: end the line, so the next one
        // (an error, or the model's output) starts on its own.
        bool all_done = true;
        for (const auto &[url, f] : files_) all_done = all_done && f.done;
        if ((all_done || !ok) && shown_) {
            std::fputc('\n', stderr);
            files_.clear();
            shown_ = false;
            last_ = -1;
        }
    }

  private:
    struct File {
        size_t downloaded = 0;
        size_t total = 0;
        bool done = false;
    };

    // The file name the URL ends with.
    static std::string name(const std::string &url) {
        std::string path = url.substr(0, url.find_first_of("?#"));
        return terminal_text(path.substr(path.find_last_of('/') + 1));
    }

    static std::string human(size_t bytes) {
        char buf[32];
        if (bytes >= (size_t{1} << 30)) {
            std::snprintf(buf, sizeof(buf), "%.1f GiB", bytes / 1073741824.0);
        } else if (bytes >= (size_t{1} << 20)) {
            std::snprintf(buf, sizeof(buf), "%.0f MiB", bytes / 1048576.0);
        } else {
            std::snprintf(buf, sizeof(buf), "%zu KiB", (bytes + 1023) / 1024);
        }
        return buf;
    }

    // "[download: NAME 37% of 774 MiB]", or "N files" for a split model;
    // redrawn when the percentage changes.
    void draw(bool force) {
        size_t downloaded = 0, total = 0;
        bool sized = true;
        for (const auto &[url, f] : files_) {
            downloaded += f.downloaded;
            total += f.total;
            sized = sized && f.total;
        }
        int pct = sized && total ? static_cast<int>(100.0 * downloaded / total) : -1;
        if (!force && pct == last_) return;
        last_ = pct;
        std::string what = files_.size() == 1
            ? name(files_.begin()->first)
            : std::to_string(files_.size()) + " files";
        std::string amount = pct >= 0
            ? " " + std::to_string(pct) + "% of " + human(total)
            : " " + human(downloaded);
        std::fprintf(stderr, "\r%s[download: %s%s]%s\033[K", dim(),
                     what.c_str(), amount.c_str(), dim_off());
        std::fflush(stderr);
        shown_ = true;
    }

    const bool live_;
    std::mutex mu_;
    std::map<std::string, File> files_; // by URL
    bool shown_ = false;                // a live line is on screen
    int last_ = -1;                     // its percentage
};

} // namespace agentfile

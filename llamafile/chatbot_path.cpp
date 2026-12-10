// -*- mode:c++;indent-tabs-mode:nil;c-basic-offset:4;coding:utf-8 -*-
// vi: set et ft=cpp ts=4 sts=4 sw=4 fenc=utf-8 :vi
//
// Copyright 2024 Mozilla Foundation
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

#include "chatbot.h"

#include <string>
#include <vector>

namespace lf {
namespace chatbot {

// the command name, then the rest of the line as a single argument.
// name must be the first token of command, since its length locates the
// start of the path.
std::vector<std::string> path_args(const char *command, const std::string &name) {
    std::vector<std::string> args = {name};
    std::string path(command + 1 + name.size());
    path.erase(0, path.find_first_not_of(" \t\r\n\v\f"));
    path.erase(path.find_last_not_of(" \t\r\n\v\f") + 1);
    if (!path.empty())
        args.push_back(path);
    return args;
}

} // namespace chatbot
} // namespace lf

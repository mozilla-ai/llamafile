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

// path_args() is the /dump and /upload path parser: the command name, then the
// whole rest of the line as one argument, with surrounding whitespace
// trimmed. These cases pin that, including the empty and all-whitespace inputs
// where a naive trim would push an empty path.

#include "chatbot.h"

#include <cstdio>
#include <string>
#include <vector>

using namespace lf::chatbot;

static int test_count = 0;
static int fail_count = 0;

static std::string describe(const std::vector<std::string> &args) {
    std::string s = "[";
    for (size_t i = 0; i < args.size(); ++i) {
        if (i)
            s += ", ";
        s += '"';
        s += args[i];
        s += '"';
    }
    s += "]";
    return s;
}

struct Case {
    const char *command;
    const char *name;
    std::vector<std::string> expected;
};

static void check(const Case &c) {
    test_count++;
    std::vector<std::string> actual = path_args(c.command, std::string(c.name));
    if (actual != c.expected) {
        fprintf(stderr,
                "FAIL: path_args(%s, %s)\n  expected: %s\n  actual:   %s\n",
                c.command, c.name, describe(c.expected).c_str(),
                describe(actual).c_str());
        fail_count++;
    }
}

int main(int argc, char *argv[]) {
    (void)argc;
    (void)argv;

    fprintf(stderr, "Running path_args tests...\n");

    const Case cases[] = {
        // no path argument: the command name is the only argument, which is
        // what makes /dump print to stdout
        {"/dump", "dump", {"dump"}},
        {"/dump ", "dump", {"dump"}},
        {"/dump    ", "dump", {"dump"}},
        {"/upload", "upload", {"upload"}},
        // a single path, spaces included, surrounding whitespace trimmed
        {"/dump file.txt", "dump", {"dump", "file.txt"}},
        {"/dump   my file.txt", "dump", {"dump", "my file.txt"}},
        {"/dump   my file.txt   ", "dump", {"dump", "my file.txt"}},
        {"/upload a b c", "upload", {"upload", "a b c"}},
        // tab and other whitespace separate the command from the path
        {"/dump\tfile.txt", "dump", {"dump", "file.txt"}},
        {"/dump\v\ffile.txt", "dump", {"dump", "file.txt"}},
        // the command name is a prefix of a path, and must not be eaten
        {"/upload uploaded.txt", "upload", {"upload", "uploaded.txt"}},
    };

    for (const Case &c : cases)
        check(c);

    if (fail_count > 0) {
        fprintf(stderr, "\n%d/%d checks FAILED\n", fail_count, test_count);
        return 1;
    }

    fprintf(stderr, "All %d checks PASSED\n", test_count);
    return 0;
}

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

#include <cassert>
#include <vector>

#include "chat.h"
#include "common.h"  // llama.cpp common (includes llama.h)
#include "llama.h"   // llamafile wrapper functions
#include "color.h"
#include "macros.h"
#include "string.h"

namespace lf {
namespace chatbot {

bool g_manual_mode;
enum Role g_role = ROLE_USER;
std::vector<common_chat_msg> g_messages;  // chat message history
struct Checkpoint {
    int tokens;
    size_t messages;
    Role role;
    bool cached = true;
};
static std::vector<Checkpoint> g_stack;
static std::vector<Checkpoint> g_undo;
std::vector<int> g_history;

const char *get_role_name(enum Role role) {
    switch (role) {
    case ROLE_USER:
        return "user";
    case ROLE_ASSISTANT:
        return "assistant";
    case ROLE_SYSTEM:
        return "system";
    default:
        __builtin_unreachable();
    }
}

const char *get_role_color(enum Role role) {
    switch (role) {
    case ROLE_USER:
        return GREEN;
    case ROLE_ASSISTANT:
        return MAGENTA;
    case ROLE_SYSTEM:
        return YELLOW;
    default:
        __builtin_unreachable();
    }
}

enum Role get_next_role(enum Role role) {
    switch (role) {
    case ROLE_USER:
        return ROLE_ASSISTANT;
    case ROLE_ASSISTANT:
        return ROLE_USER;
    case ROLE_SYSTEM:
        return ROLE_USER;
    default:
        __builtin_unreachable();
    }
}

enum Role cycle_role(enum Role role) {
    switch (role) {
    case ROLE_USER:
        return ROLE_ASSISTANT;
    case ROLE_ASSISTANT:
        return ROLE_SYSTEM;
    case ROLE_SYSTEM:
        return ROLE_USER;
    default:
        __builtin_unreachable();
    }
}

int tokens_used(void) {
    return g_history.size();
}

std::string describe_token(int token) {
    const llama_vocab *vocab = llama_model_get_vocab(g_model);
    if (token == llama_vocab_bos(vocab))
        return "§";
    if (token == llama_vocab_eos(vocab))
        return "∎";
    if (token == llama_vocab_cls(vocab))
        return "⌘";
    if (token == llama_vocab_sep(vocab))
        return "⋯";
    if (token == llama_vocab_pad(vocab))
        return "␣";
    if (token == llama_vocab_nl(vocab))
        return "↵";
    if (llama_vocab_is_eog(vocab, token))
        return "⌟";
    if (llama_vocab_is_control(vocab, token))
        return "∷";
    std::string s = token_to_piece(g_ctx, token, DONT_RENDER_SPECIAL_TOKENS);
    if (s.empty())
        return "↯";
    return s;
}

std::string describe_erasure(int begin, int end) {
    assert(begin <= end);
    assert(end <= tokens_used());
    std::string description;
    int pos = begin;
    while (pos < end && description.size() < 63)
        description += describe_token(g_history[pos++]);
    if (!description.empty() && pos < end)
        description += " ...";
    description = collapse(description);
    if (pos == end && description.empty())
        description = "<absolute end>";
    return description;
}

std::string describe_position(int pos) {
    assert(pos <= tokens_used());
    std::string description;
    while (pos > 0 && description.size() < 63)
        description = describe_token(g_history[--pos]) + description;
    if (!description.empty() && pos > 0)
        description = std::string("... ") + description;
    description = collapse(description);
    if (!pos && description.empty())
        description = "<absolute beginning>";
    return description;
}

static void fix_stack(std::vector<Checkpoint> *stack) {
    while (!stack->empty() && (stack->back().messages > g_messages.size() ||
                               (stack->back().cached && stack->back().tokens > tokens_used())))
        stack->pop_back();
}

void fix_stacks(void) {
    fix_stack(&g_undo);
    fix_stack(&g_stack);
}

void invalidate_chat_positions(int prefix) {
    for (auto *stack : {&g_undo, &g_stack})
        for (auto &point : *stack)
            if (point.tokens > prefix)
                point.cached = false;
}

static std::string describe_checkpoint(const Checkpoint &point) {
    if (point.cached)
        return describe_position(point.tokens);
    return std::to_string(point.messages) + " chat messages";
}

static bool restore(const Checkpoint &point) {
    if (point.cached) {
        if (!rewind(point.tokens))
            return false;
        g_messages.resize(point.messages);
    } else {
        std::vector<common_chat_msg> messages(g_messages.begin(), g_messages.begin() + point.messages);
        if (!restore_chat_messages(messages))
            return false;
        g_messages = std::move(messages);
    }
    g_role = g_manual_mode ? point.role : ROLE_USER;
    return true;
}

void record_undo(void) {
    if (g_undo.empty() || !g_undo.back().cached || g_undo.back().tokens != tokens_used())
        g_undo.push_back({tokens_used(), g_messages.size(), g_role});
    else {
        g_undo.back().messages = g_messages.size();
        g_undo.back().role = g_role;
    }
}

void on_undo(const std::vector<std::string> &args) {
    while (!g_undo.empty() && g_undo.back().cached && g_undo.back().tokens == tokens_used())
        g_undo.pop_back();
    if (g_undo.empty()) {
        err("error: no further undo actions possible");
        return;
    }
    printf(FAINT "restoring conversation to: %s" RESET "\n",
           describe_checkpoint(g_undo.back()).c_str());
    if (!restore(g_undo.back()))
        return;
    g_undo.pop_back();
    fix_stacks();
}

void on_forget(const std::vector<std::string> &args) {
    bool text_chat = !g_mtmd && !is_base_model();
    if (!text_chat && g_undo.size() < 2) {
        err("error: nothing left to forget");
        return;
    }
    Checkpoint begin{0, 0, ROLE_USER};
    Checkpoint end{tokens_used(), g_messages.size(), g_role};
    if (text_chat) {
        // Keep the system prefix and remove the oldest exchange, as in the API backend.
        while (begin.messages < g_messages.size() && g_messages[begin.messages].role == "system")
            ++begin.messages;
        end.messages = begin.messages;
        if (end.messages < g_messages.size())
            ++end.messages;
        if (end.messages < g_messages.size() && g_messages[end.messages].role == "assistant")
            ++end.messages;
    } else {
        begin = g_undo[1];
        if (g_undo.size() > 2)
            end = g_undo[2];
    }
    bool cached = !text_chat && begin.cached && end.cached;
    if (cached ? end.tokens == begin.tokens : end.messages == begin.messages) {
        err("error: nothing left to forget");
        return;
    }
    auto messages = g_messages;
    messages.erase(messages.begin() + begin.messages, messages.begin() + end.messages);
    if (cached) {
        printf(FAINT "forgetting: %s" RESET "\n", describe_erasure(begin.tokens, end.tokens).c_str());
        llama_memory_t mem = llama_get_memory(g_ctx);
        llama_memory_seq_rm(mem, 0, begin.tokens, end.tokens);
        llama_memory_seq_add(mem, 0, end.tokens, -1, begin.tokens - end.tokens);
        g_history.erase(g_history.begin() + begin.tokens, g_history.begin() + end.tokens);
    } else {
        if (!restore_chat_messages(messages))
            return;
        printf(FAINT "oldest exchange forgotten (%zu messages remaining)" RESET "\n", messages.size());
    }
    g_messages = std::move(messages);
    for (auto *stack : {&g_undo, &g_stack}) {
        std::erase_if(*stack, [&](const Checkpoint &point) {
            if (cached && point.cached)
                return begin.tokens <= point.tokens && point.tokens < end.tokens;
            return begin.messages <= point.messages && point.messages < end.messages;
        });
        for (auto &point : *stack) {
            if (point.messages >= end.messages)
                point.messages -= end.messages - begin.messages;
            if (text_chat && point.messages >= begin.messages)
                point.cached = false;
            if (cached && point.cached && point.tokens >= end.tokens)
                point.tokens -= end.tokens - begin.tokens;
        }
    }
    fix_stacks();
}

bool rewind(int pos) {
    assert(pos <= tokens_used());
    llama_memory_t mem = llama_get_memory(g_ctx);
    if (!llama_memory_seq_rm(mem, 0, pos, -1)) {
        if (g_mtmd)
            return false;
        std::vector<int> retained(g_history.begin(), g_history.begin() + pos);
        llama_memory_clear(mem, true);
        g_history.clear();
        if (!eval_tokens(std::move(retained))) {
            invalidate_chat_positions(0);
            return false;
        }
        return true;
    }
    g_history.resize(pos);
    return true;
}

void on_manual(const std::vector<std::string> &args) {
    if (is_base_model()) {
        err("error: /manual mode not supported on base models");
        return;
    }
    if (args.size() == 1) {
        g_manual_mode = !g_manual_mode;
    } else if (args.size() == 2 && (args[1] == "on" || args[1] == "off")) {
        g_manual_mode = args[1] == "on";
    } else {
        err("error: bad /manual command\n"
            "usage: /manual [on|off]");
        return;
    }
    fprintf(stderr, FAINT "manual mode %s" RESET "\n", g_manual_mode ? "enabled" : "disabled");
    if (!g_manual_mode)
        g_role = ROLE_USER;
}

void on_context(const std::vector<std::string> &args) {
    int configured_context = llama_n_ctx(g_ctx);
    int max_context = llama_model_n_ctx_train(g_model);
    printf("%d out of %d context tokens used (%d tokens remaining)\n", tokens_used(),
           configured_context, configured_context - tokens_used());
    if (configured_context < max_context)
        printf("use the `-c %d` flag at startup for maximum context\n", max_context);
}

void on_clear(const std::vector<std::string> &args) {
    if (!rewind(0))
        return;
    g_messages.clear();
    g_role = ROLE_USER;
    g_pending_file_content.clear();
    g_stack.clear();
    g_undo.clear();
}

void print_stack(void) {
    for (size_t i = g_stack.size(); i--;) {
        const auto &point = g_stack[i];
        if (point.cached)
            printf("%12d " FAINT "(%s)" RESET "\n", point.tokens, describe_position(point.tokens).c_str());
        else
            printf("%12s " FAINT "(%s)" RESET "\n", "-", describe_checkpoint(point).c_str());
    }
}

void on_push(const std::vector<std::string> &args) {
    g_stack.push_back({tokens_used(), g_messages.size(), g_role});
    print_stack();
}

void on_pop(const std::vector<std::string> &args) {
    if (g_stack.empty()) {
        err("error: context length stack is empty");
        return;
    }
    if (!restore(g_stack.back()))
        return;
    printf(BOLD "%12d" RESET " restored " FAINT "(%s)" RESET "\n", tokens_used(),
           describe_position(tokens_used()).c_str());
    g_stack.pop_back();
    fix_stacks();
    print_stack();
}

void on_stack(const std::vector<std::string> &args) {
    if (g_stack.empty()) {
        printf(FAINT "stack is currently empty (try using /push)" RESET "\n");
        return;
    }
    print_stack();
}

void on_dump(const std::vector<std::string> &args) {
    int fd = 1;
    if (args.size() >= 2) {
        if ((fd = creat(args[1].c_str(), 0644)) == -1) {
            perror(args[1].c_str());
            return;
        }
    }
    std::string s;
    for (auto id : g_history)
        s += token_to_piece(g_ctx, id, RENDER_SPECIAL_TOKENS);
    if (!s.empty() && s[s.size() - 1] != '\n')
        s += '\n';
    write(fd, s.data(), s.size());
    if (args.size() >= 2)
        close(fd);
}

} // namespace chatbot
} // namespace lf

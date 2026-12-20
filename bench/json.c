// A JSON parser as a fuzzing target: recursion, strings, numbers and the heap
#include <ctype.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum Type { FALSE, TRUE, NUMBER, STRING, ARRAY, OBJECT, NOTHING };

typedef struct Value {
    enum Type type;
    double number;
    char *text; // String, or key within an object
    struct Value *child, *next;
} Value;

static const char *at, *end;
static int depth;

static Value *parse_value(void);

static void skip_space(void) {
    while (at < end && isspace((unsigned char)*at)) at++;
}

static int take(char c) {
    if (at >= end || *at != c) return 0;
    at++;
    return 1;
}

static void destroy(Value *value) {
    while (value) {
        Value *next = value->next;
        destroy(value->child);
        free(value->text);
        free(value);
        value = next;
    }
}

static int parse_hex(void) {
    int code = 0;
    for (int i = 0; i < 4 && at < end; i++) {
        int digit = *at++;
        code = code * 16 + (isdigit(digit) ? digit - '0' : (digit | 32) - 'a' + 10);
    }
    return code;
}

static char *parse_string(void) {
    if (!take('"')) return NULL;
    size_t length = 0, capacity = 16;
    char *text = malloc(capacity);
    while (at < end && *at != '"') {
        char c = *at++;
        if (c == '\\' && at < end) {
            c = *at++;
            if (c == 'n') c = '\n';
            else if (c == 't') c = '\t';
            else if (c == 'u') c = parse_hex();
        }
        if (length + 1 >= capacity) text = realloc(text, capacity *= 2);
        text[length++] = c;
    }
    text[length] = 0;
    if (take('"')) return text;
    free(text);
    return NULL;
}

static int parse_number(double *number) {
    char digits[40], *rest;
    size_t length = 0;
    while (at < end && length < sizeof digits - 1 && (isalnum((unsigned char)*at) || strchr(".+-", *at))) {
        if (!*at) break;
        digits[length++] = *at++;
    }
    digits[length] = 0;
    *number = strtod(digits, &rest);
    return *rest == 0;
}

static int parse_word(const char *word) {
    size_t length = strlen(word);
    if ((size_t)(end - at) < length || memcmp(at, word, length)) return 0;
    at += length;
    return 1;
}

// Parse the members of an array or object behind its opening bracket
static int parse_members(Value *parent, char close) {
    Value **tail = &parent->child;
    skip_space();
    if (take(close)) return 1;
    for (;;) {
        char *key = NULL;
        if (parent->type == OBJECT) {
            skip_space();
            if (!(key = parse_string())) return 0;
            skip_space();
            if (!take(':')) { free(key); return 0; }
        }
        Value *member = parse_value();
        if (!member) { free(key); return 0; }
        if (member->text) free(key); else member->text = key;
        *tail = member;
        tail = &member->next;
        skip_space();
        if (take(close)) return 1;
        if (!take(',')) return 0;
    }
}

static Value *parse_value(void) {
    skip_space();
    if (at >= end || depth > 64) return NULL;
    Value *value = calloc(1, sizeof *value);
    int ok = 1;
    depth++;
    if (*at == '"') {
        value->type = STRING;
        ok = (value->text = parse_string()) != NULL;
    } else if (*at == '-' || isdigit((unsigned char)*at)) {
        value->type = NUMBER;
        ok = parse_number(&value->number);
    } else if (take('[')) {
        value->type = ARRAY;
        ok = parse_members(value, ']');
    } else if (take('{')) {
        value->type = OBJECT;
        ok = parse_members(value, '}');
    } else if (parse_word("true")) {
        value->type = TRUE;
    } else if (parse_word("null")) {
        value->type = NOTHING;
    } else {
        ok = parse_word("false");
    }
    depth--;
    if (ok) return value;
    destroy(value);
    return NULL;
}

static double sum(const Value *value) {
    double total = 0;
    for (; value; value = value->next) {
        total += value->number + sum(value->child) + (value->text ? strlen(value->text) : 0);
    }
    return total;
}

int main(void) {
    static char input[4096];
    at = input;
    end = input + fread(input, 1, sizeof input, stdin);
    Value *value = parse_value();
    skip_space();
    printf("%s %g\n", value && at == end ? "valid" : "invalid", sum(value));
    destroy(value);
    return 0;
}

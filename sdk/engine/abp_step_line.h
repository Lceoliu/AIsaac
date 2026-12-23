// Parse S repeat move shoot bomb item [pill [drop]]. Missing fields default to zero.
// Return 1 on success and 3 for a malformed line.
#ifndef ABP_STEP_LINE_H
#define ABP_STEP_LINE_H
static int abp_step_line_parse(const char *line, long long v[7]) {
    const char *c = line + 1;
    v[5] = 0;
    v[6] = 0;
    for (int i = 0; i < 7; i++) {
        if (i >= 5 && *c == 0) break;
        if (*c != ' ') return 3;
        c++;
        if (*c < '0' || *c > '9') return 3;
        long long x = 0;
        int digits = 0;
        while (*c >= '0' && *c <= '9') {
            x = x * 10 + (*c - '0');
            c++;
            if (++digits > 9) return 3;
        }
        v[i] = x;
    }
    return *c == 0 ? 1 : 3;
}
#endif

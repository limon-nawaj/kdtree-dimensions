/* Bucket k-d tree for exact 1-nearest-neighbor search.
 * Median split at every internal node; points live in leaf buckets.
 * Split axis: cyclic (depth mod d) or widest spread (Friedman et al., 1977).
 * Counters report distance computations and nodes visited per query batch. */
#include <stdlib.h>
#include <string.h>
#include <float.h>

typedef struct { int lo, hi, axis, left, right; double split; } Node;

typedef struct {
    int n, d, leafsize, rule, nnodes, cap;
    double *pts;   /* reordered copy, n*d */
    int *idx;      /* original index of each reordered point */
    Node *nodes;
} KDTree;

static double *g_pts; static int g_d;

static void swap_int(int *a, int *b) { int t = *a; *a = *b; *b = t; }

/* quickselect on idx[lo..hi) so that element k is the median along axis */
static void select_k(int *idx, int lo, int hi, int k, int axis) {
    while (hi - lo > 1) {
        int mid = lo + (hi - lo) / 2;
        double pv = g_pts[(size_t)idx[mid] * g_d + axis];
        swap_int(&idx[mid], &idx[hi - 1]);
        int store = lo;
        for (int i = lo; i < hi - 1; i++)
            if (g_pts[(size_t)idx[i] * g_d + axis] < pv) swap_int(&idx[i], &idx[store++]);
        swap_int(&idx[store], &idx[hi - 1]);
        if (store == k) return;
        if (k < store) hi = store; else lo = store + 1;
    }
}

static int new_node(KDTree *t) {
    if (t->nnodes == t->cap) { t->cap *= 2; t->nodes = realloc(t->nodes, sizeof(Node) * t->cap); }
    return t->nnodes++;
}

static int build_rec(KDTree *t, int *idx, int lo, int hi, int depth) {
    int id = new_node(t);
    t->nodes[id].lo = lo; t->nodes[id].hi = hi;
    t->nodes[id].left = t->nodes[id].right = -1;
    if (hi - lo <= t->leafsize) return id;
    int axis;
    if (t->rule == 0) axis = depth % t->d;
    else { /* widest spread */
        double best = -1; axis = 0;
        for (int a = 0; a < t->d; a++) {
            double mn = DBL_MAX, mx = -DBL_MAX;
            for (int i = lo; i < hi; i++) {
                double v = g_pts[(size_t)idx[i] * g_d + a];
                if (v < mn) mn = v; if (v > mx) mx = v;
            }
            if (mx - mn > best) { best = mx - mn; axis = a; }
        }
    }
    int mid = lo + (hi - lo) / 2;
    select_k(idx, lo, hi, mid, axis);
    double split = g_pts[(size_t)idx[mid] * g_d + axis];
    t->nodes[id].axis = axis; t->nodes[id].split = split;
    int l = build_rec(t, idx, lo, mid, depth + 1);
    int r = build_rec(t, idx, mid, hi, depth + 1);
    t->nodes[id].left = l; t->nodes[id].right = r;
    return id;
}

KDTree *kd_build(const double *pts, int n, int d, int leafsize, int rule) {
    KDTree *t = calloc(1, sizeof(KDTree));
    t->n = n; t->d = d; t->leafsize = leafsize < 1 ? 1 : leafsize; t->rule = rule;
    t->cap = 1024; t->nodes = malloc(sizeof(Node) * t->cap);
    t->idx = malloc(sizeof(int) * n);
    for (int i = 0; i < n; i++) t->idx[i] = i;
    g_pts = (double *)pts; g_d = d;
    build_rec(t, t->idx, 0, n, 0);
    t->pts = malloc(sizeof(double) * (size_t)n * d);
    for (int i = 0; i < n; i++) memcpy(t->pts + (size_t)i * d, pts + (size_t)t->idx[i] * d, sizeof(double) * d);
    return t;
}

typedef struct { const double *q; double best; int besti; long dist, nodes; } Q;

static void search(const KDTree *t, int id, Q *s) {
    const Node *nd = &t->nodes[id];
    s->nodes++;
    if (nd->left < 0) {
        int d = t->d;
        for (int i = nd->lo; i < nd->hi; i++) {
            const double *p = t->pts + (size_t)i * d;
            double acc = 0;
            for (int a = 0; a < d; a++) { double z = p[a] - s->q[a]; acc += z * z; }
            s->dist++;
            if (acc < s->best) { s->best = acc; s->besti = i; }
        }
        return;
    }
    double diff = s->q[nd->axis] - nd->split;
    int first = diff < 0 ? nd->left : nd->right;
    int second = diff < 0 ? nd->right : nd->left;
    search(t, first, s);
    if (diff * diff < s->best) search(t, second, s);   /* pruning test */
}

void kd_query(const KDTree *t, const double *qs, int m, int *out_idx, double *out_d2,
              long *dist_counts, long *node_counts) {
    for (int j = 0; j < m; j++) {
        Q s = { qs + (size_t)j * t->d, DBL_MAX, -1, 0, 0 };
        search(t, 0, &s);
        out_idx[j] = t->idx[s.besti]; out_d2[j] = s.best;
        dist_counts[j] = s.dist; node_counts[j] = s.nodes;
    }
}

int kd_nnodes(const KDTree *t) { return t->nnodes; }

void kd_free(KDTree *t) { free(t->pts); free(t->idx); free(t->nodes); free(t); }

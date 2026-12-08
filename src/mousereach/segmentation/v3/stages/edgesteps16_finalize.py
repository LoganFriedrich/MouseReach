"""edgesteps 16b: assemble the chain and the numbers of v16a.

Videos where step 16 placed a cut (_chain\\v16a0; numbers read by edgesteps_numbers.py --label v16a0, then step 9 where that cannot read: edgesteps9_numbers.py --label v16a1
--base v16a0): chain and numbers of v16a1. Every other video: the stored chain and numbers of v11a, copied unchanged (so no v11a segment of an unchanged video can be lost or
renumbered). Written: _chain\\v16a and _numbers\\v16a for all videos in the base.

Arguments (read from sys.argv by the runner): [--label v16a] [--base v11a]
"""
import shutil
import sys

from . import edgesteps_common as S


def main():
    a = sys.argv
    label = a[a.index("--label") + 1] if "--label" in a else "v16a"
    base = a[a.index("--base") + 1] if "--base" in a else "v11a"
    changed = {p.stem for p in (S.OUT / "_chain" / (label + "0")).glob("*.json")}
    dst_c, dst_n = S.OUT / "_chain" / label, S.OUT / "_numbers" / label
    dst_c.mkdir(parents=True, exist_ok=True)
    dst_n.mkdir(parents=True, exist_ok=True)
    n = 0
    for p in sorted((S.OUT / "_chain" / base).glob("*.json")):
        v = p.stem
        if v in changed:
            src_c, src_n = S.OUT / "_chain" / (label + "1"), S.OUT / "_numbers" / (label + "1")
        else:
            src_c, src_n = S.OUT / "_chain" / base, S.OUT / "_numbers" / base
        shutil.copyfile(src_c / (v + ".json"), dst_c / (v + ".json"))
        shutil.copyfile(src_n / (v + ".json"), dst_n / (v + ".json"))
        n += 1
    print("videos %d, with a new cut %d" % (n, len(changed)))


def stage_main():
    """the entry the runner calls (the script's own command-line entry; its arguments are read from sys.argv)"""
    sys.exit(main())


if __name__ == "__main__":
    stage_main()

cd /home/claude/ls_repo
L=real/runs/topocheck/20261203-120909-stage2crlong-ls-4
A="--stage1 real/runs/learning/20261130-080135-stage1n-ls-4 --stage0 real/runs/learning/20261130-075048-stage0-ls-4 --types deepseek,glm,qwen --stage2 real/runs/learning/20261130-080617-stage2r-ls-4 --stage2c real/runs/learning/20261130-082135-stage2cr-ls-4"
B="--stage1 real/runs/learning_gpt/20261130-182627-stage1n-ls-4 --stage0 real/runs/learning_gpt/20261130-182526-stage0-ls-4 --types gpt --stage2 real/runs/learning_gpt/20261130-182656-stage2r-ls-4 --stage2c real/runs/learning_gpt/20261130-182836-stage2cr-ls-4"
COMMON="--stage4m1 real/runs/learning_gpt/20261130-184901-stage4m1-ls-4 --extra real/runs/learning_gpt/20261130-185339-stage4m1b-ls-4 $L --spec lean --bootstrap 0 --rule-from real/runs/learning_gpt/lean-plain-fit/fit_report.json"
run() { tag=$1; var=$2; shift 2
  python scripts/topology/variant_fit.py $var --config /tmp/variants/nodegree.yaml fit "$@" $COMMON > /tmp/variants/$tag.log 2>&1
  d=$(grep -o "/tmp/variants/runs/[^ ]*fit-ls-4" /tmp/variants/$tag.log | tail -1); echo "$tag $d" >> /tmp/variants/index_rho.txt; }
for r in 0 0.25 0.5 0.75 1; do
  run rho$r-gpt scale:$r $B &
  sleep 3; run rho$r-A scale:$r $A; wait
done
echo ALLDONE >> /tmp/variants/index_rho.txt

import json
d=json.load(open('data/baselines/THREE_AXIS_MECHANISM.json'))
print("THE SATURATED REGION: where UNIQUE exposure is flat and the other two axes keep moving.")
print("   This is the only segment in which the three axes DISAGREE, so it is the only one that")
print("   can say which of them the degradation tracks.")
for arm,v in d['arms'].items():
    s=v.get('series') or []
    if len(s)<2: continue
    mx=max(r['unique_hypotheses'] for r in s)
    sat=[r for r in s if r['unique_hypotheses'] >= 0.99*mx]
    if len(sat)<2:
        print("\n   %-30s fewer than 2 points in the saturated region"%arm); continue
    a,b=sat[0],sat[-1]
    du=b['unique_hypotheses']-a['unique_hypotheses']
    print("\n   %s%s"%(arm,'  *** CONTAMINATED ***' if v.get('contaminated') else ''))
    print("      segment step %d -> %d  (%d points at >=99%% of max coverage)"%(a['step'],b['step'],len(sat)))
    print("      unique hypotheses   %d -> %d        change %+d  (%+.1f%%)"
          %(a['unique_hypotheses'],b['unique_hypotheses'],du,100*du/max(a['unique_hypotheses'],1)))
    print("      repeated presentations %d -> %d   change %+d  (%.2fx)"
          %(a['repeated_presentations'],b['repeated_presentations'],
            b['repeated_presentations']-a['repeated_presentations'],
            b['repeated_presentations']/max(a['repeated_presentations'],1)))
    print("      validation          %.4f -> %.4f   change %+.4f"
          %(a['validation_hypothesis'],b['validation_hypothesis'],
            b['validation_hypothesis']-a['validation_hypothesis']))
    worse = b['validation_hypothesis']>a['validation_hypothesis']
    print("      -> validation %s while unique exposure is FLAT, so in this segment the change"
          %('WORSENS' if worse else 'improves'))
    print("         cannot be attributed to unique supply; it tracks repetition or steps.")

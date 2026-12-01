"""Register the counterbalanced carrier correction after the original 792 first native returns."""
from collections import Counter
import hashlib
from pathlib import Path
from auxiliary_plan import OUT,AXES,CARRIERS,read,digest,fixed
R2=OUT.parent/'auxiliary-c-v2'
OLDPIN='d9c30274540738985d07a260799cdb7a8f9a2b709ac47b3946635ebf5d6275fa'
def uid(*parts):return hashlib.sha256('|'.join(('ordinary-english-C-first-return-carrier-repair-v1',*parts)).encode()).hexdigest()[:32]
def register():
 R2.mkdir(mode=0o700,exist_ok=True)
 assert digest(OUT/'registration.json')==OLDPIN
 first=read(OUT/'first-792-all-returns.json');prior=read(OUT/'first-792-clashes.json')
 assert len(first)==792 and prior['new_unique_count']==786 and len(prior['repeated_pcm_groups'])==6 and not prior['exact_prior_overlap']
 groups=prior['repeated_pcm_groups']
 assert all({r['pair'] for r in g}=={'ice/eyes','ice/icing'} and len({(r['voice_family'],r['word'],r['phrase']) for r in g})==1 for g in groups)
 pairs=[pair for group in AXES.values() for pair in group];i=pairs.index('ice/icing')
 j=next(k for k,p in enumerate(pairs) if k%2!=i%2 and set(p.split('/')).isdisjoint(pairs[i].split('/')))
 assert (i,j)==(17,0);changed={pairs[n] for n in (i,j)}
 orig=read(OUT/'design.json');lookup={r['id']:r for r in first};updated=[];changed_rows=[];link=[]
 for old in orig:
    k=old['id']
    if old['pair'] not in changed:
        row=old.copy();status='retained-original'
    else:
        new_pair=uid('pair',old['pair_id'])
        row={**old,'id':uid('row',k),'pair_id':new_pair,'seed':int(new_pair[:7],16),
             'carrier':CARRIERS[1-CARRIERS.index(old['carrier'])]}
        row['phrase']=row['carrier'].format(row['word'])
        status='supplemental-new-input';changed_rows.append(row)
    row['slot_origin']=status;row['original_id']=k
    link.append(dict(id=row['id'],original_id=k,slot_origin=status,original_pcm_sha256=lookup[k]['pcm_sha256'],original_pair_id=old['pair_id'],revised_pair_id=row['pair_id']))
    updated.append(row)
 fixed(R2/'design.json',sorted(updated,key=lambda r:r['id']))
 fixed(R2/'slot-map-before.json',sorted(link,key=lambda r:r['id']))
 fixed(R2/'supplement-88-design.json',sorted(changed_rows,key=lambda r:r['id']))
 keep=[r for r in orig if r['pair'] not in changed]
 assert len(updated)==len({r['id'] for r in updated})==792 and len(keep)==len({lookup[r['id']]['pcm_sha256'] for r in keep})==704 and len(changed_rows)==88
 assert len({r['phrase']+'|'+r['voice_family'] for r in updated})==792
 assert all(sorted(Counter(r['carrier'] for r in updated if r['voice']==v).values())==[18,18] for v in {r['voice'] for r in updated})
 for pair in pairs:
    assert sorted(Counter(r['carrier'] for r in updated if r['pair']==pair).values())==[22,22]
 pub=dict(schema='ordinary-English-supplement-after-synthesis-v1',previous_public_source='7d71012b2ed06446dc1a9246d6d2f22e66cb44bd',
    previous_public_method='91c0998641bcabd4983fe09867108824af6d98bc',scope='Ordinary development source repair only. All 792 original draws are permanently retained; all 786 distinct original inputs join the full historical exclusion ledger. No wake-word or formal trial eligibility.',
    timing='Registered after full original synthesis and per-row PCM identity/registered phone verification, before any supplemental synthesis or new XLSR results; six first-population duplicate groups observed.',
    original_registration_sha256=OLDPIN,original_design_sha256=digest(OUT/'design.json'),first_native_count=792,first_unique_pcm_count=786,
    first_overlap_with_7158=0,first_collisions_by_engine={'espeak-ng-formant':2,'kokoro-82m-v1-quantized':4,'flite-clustergen':0},
    original_all_792_receipts_index_sha256=digest(OUT/'first-792-all-returns.json'),collision_ledger_sha256=digest(OUT/'first-792-clashes.json'),
    supplement_freshness_history_sha256=digest(OUT/'after-first-attempts.json'),supplement_freshness_history_count=7944,
    role_rule='Swap carriers for ice/icing at 0-based original pair index 17 and the first oppositely indexed pair sharing no word, index 0 vat/bat. Change both members for every one of the 22 sources. A 44-draw one-pair flip would leave 8 versus 10 carrier pairs in each source. This 88-draw fixed correction preserves nine versus nine pairs per source and eleven versus eleven parent voices per carrier per pair.',
    input_parameters='All model, lexicon, style rows, speaking rate and native-event validation parameters remain bound to the original enrollment. Both sides share the recomputed pair seed. New row and pair IDs derive from SHA256(UTF8(ordinary-english-C-first-return-carrier-repair-v1 | row/pair | original-id)) without whitespace around pipe; pair seed is integer first 7 hex digits of new pair ID.',
    changed_pairs=sorted(changed),source_parents=22,retained_rows=704,retained_rows_unique_pcm=704,supplemental_new_rows=88,revised_utterance_slots=792,
    revised_design_sha256=digest(R2/'design.json'),supplemental_88_design_sha256=digest(R2/'supplement-88-design.json'),slot_map_before_sha256=digest(R2/'slot-map-before.json'),
    no_retries=True,old_source_never_rerun=True,missing_or_colliding_new_draw='Retain it as an actual failure. No automatic redraw.',plan_script_sha256=digest(Path(__file__)))
 fixed(R2/'registration.json',pub)
 print(digest(R2/'registration.json'),digest(R2/'design.json'),digest(R2/'slot-map-before.json'))
if __name__=='__main__':register()

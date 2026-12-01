/* Native Pico text chain stops at post-lexical sentence phonology.
 * It never constructs PAM, CEP, SIG, or any acoustic synthesizer. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "picoapi.h"
#include "picoapid.h"
#include "picodata.h"
#include "picotok.h"
#include "picopr.h"
#include "picowa.h"
#include "picosa.h"
#include "picoacph.h"
#include "picospho.h"
#define CHECK(f) do { if ((f) != PICO_OK) return 2; } while (0)
int main(int argc, char **argv) {
    if (argc != 4) return 1;
    const pico_Char *name = (const pico_Char *)"sentence_only";
    void *arena = calloc(1, 8000000);
    pico_System sys; pico_Resource resources[2]; picorsrc_Voice bank;
    CHECK(pico_initialize(arena,8000000,&sys)); CHECK(pico_createVoiceDefinition(sys,name));
    for (int i=0; i<2; i++) {
        char asset[200];
        CHECK(pico_loadResource(sys,(const pico_Char *)argv[i+1],&resources[i]));
        CHECK(pico_getResourceName(sys,resources[i],asset));
        CHECK(pico_addResourceToVoiceDefinition(sys,name,(const pico_Char *)asset));
    }
    CHECK(picorsrc_createVoice(sys->rm,(const picoos_char *)name,&bank));
    picodata_CharBuffer cb[7]; picodata_ProcessingUnit pu[6];
    for (int i=0; i<7; i++) cb[i]=picodata_newCharBuffer(sys->common->mm,sys->common,8192);
#define MAKE(i, fn) pu[i]=fn(sys->common->mm,sys->common,cb[i],cb[i+1],bank)
    MAKE(0,picotok_newTokenizeUnit); MAKE(1,picopr_newPreprocUnit); MAKE(2,picowa_newWordAnaUnit);
    MAKE(3,picosa_newSentAnaUnit); MAKE(4,picoacph_newAccPhrUnit); MAKE(5,picospho_newSentPhoUnit);
    for (int i=0; i<6; i++) if (!pu[i]) return 2;
    for (size_t i=0;i<=strlen(argv[3]);i++) CHECK(picodata_cbPutCh(cb[0],argv[3][i]));
    int active; unsigned cycles=0,syllables=0;
    do {
        active=0;
        for(int i=0;i<6;i++) {
            picoos_uint16 used=0;
            int step=pu[i]->step(pu[i],0,&used);
            if(step == PICODATA_PU_ERROR || ++cycles>1000000) return 3;
            active |= (step!=PICODATA_PU_IDLE);
        }
        picoos_uint8 item[512]; picoos_uint16 n=0; int rc;
        while ((rc=picodata_cbGetItem(cb[6],item,sizeof(item),&n))==PICO_OK) {
            if (n!=4+item[3]) return 4;
            if (item[0]==PICODATA_ITEM_SYLLPHON) {
                printf("SYLL"); for (int j=4;j<n;j++) printf("\t%u",item[j]); puts(""); syllables++;
            }
        }
        if (rc != PICO_EOF) return 4;
    } while (active);
    printf("STOP_AFTER_SPHO\t%u\n",syllables);
    for (int i=5;i>=0;i--) picodata_disposeProcessingUnit(sys->common->mm,&pu[i]);
    for (int i=6;i>=0;i--) picodata_disposeCharBuffer(sys->common->mm,&cb[i]);
    CHECK(picorsrc_releaseVoice(sys->rm,&bank)); CHECK(pico_releaseVoiceDefinition(sys,name));
    for(int i=1;i>=0;i--) CHECK(pico_unloadResource(sys,&resources[i]));
    CHECK(pico_terminate(&sys)); free(arena); return syllables ? 0 : 5;
}

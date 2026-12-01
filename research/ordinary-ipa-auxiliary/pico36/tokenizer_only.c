/* Starts just the native front-end tokenizer. No acoustic or wave processing unit is created. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "picoapi.h"
#include "picoapid.h"
#include "picodata.h"
#include "picotok.h"
#define OK(f) do { if((f)!=PICO_OK)return 2; }while(0)
int main(int argc,char **argv){
    if(argc!=4)return 1;
    const pico_Char *v=(const pico_Char*)"parse";
    void *arena=calloc(1,8000000);pico_System s;pico_Resource rs[2];picorsrc_Voice bank;
    OK(pico_initialize(arena,8000000,&s));OK(pico_createVoiceDefinition(s,v));
    for(int i=0;i<2;i++){char n[200];OK(pico_loadResource(s,(const pico_Char*)argv[i+1],&rs[i]));OK(pico_getResourceName(s,rs[i],n));OK(pico_addResourceToVoiceDefinition(s,v,(const pico_Char*)n));}
    OK(picorsrc_createVoice(s->rm,(const picoos_char*)v,&bank));
    picodata_CharBuffer in=picodata_newCharBuffer(s->common->mm,s->common,8192);
    picodata_CharBuffer out=picodata_newCharBuffer(s->common->mm,s->common,8192);
    picodata_ProcessingUnit tok=picotok_newTokenizeUnit(s->common->mm,s->common,in,out,bank);if(!tok)return 2;
    for(unsigned long i=0;i<=strlen(argv[3]);i++){OK(picodata_cbPutCh(in,argv[3][i]));}
    unsigned iter=0,words=0;picodata_step_result_t step;
    do {
        picoos_uint16 used=0;step=tok->step(tok,0,&used);
        if(step==PICODATA_PU_ERROR||++iter>4096)return 2;
        picoos_uint8 packet[512];picoos_uint16 len=0;int rc;
        while((rc=picodata_cbGetItem(out,packet,sizeof(packet),&len))==PICO_OK){
            if(len<4 || len!=4+packet[3])return 2;
            if(packet[0]==PICODATA_ITEM_CMD && packet[1]==PICODATA_ITEMINFO1_CMD_PHONEME && packet[2]==PICODATA_ITEMINFO2_CMD_START){
                printf("FORCED\t");for(int j=4;j<len;++j)printf("%02x",packet[j]);putchar('\n');words++;
            }
            if(packet[0]==PICODATA_ITEM_CMD && packet[1]==PICODATA_ITEMINFO1_CMD_SPEED && packet[2]==PICODATA_ITEMINFO2_CMD_ABSOLUTE){if(len!=6)return 2;printf("SPEED\t%u\n",packet[4]+256u*packet[5]);}
        }
        if(rc!=PICO_EOF)return 2;
    } while(step!=PICODATA_PU_IDLE);
    printf("WORDS\t%u\n",words);
    picodata_disposeProcessingUnit(s->common->mm,&tok);picodata_disposeCharBuffer(s->common->mm,&in);picodata_disposeCharBuffer(s->common->mm,&out);
    OK(picorsrc_releaseVoice(s->rm,&bank));OK(pico_releaseVoiceDefinition(s,v));for(int i=1;i>=0;i--){OK(pico_unloadResource(s,&rs[i]));}
    OK(pico_terminate(&s));free(arena);return 0;
}

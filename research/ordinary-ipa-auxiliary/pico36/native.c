#define _GNU_SOURCE
#include <ctype.h>
#include <dlfcn.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "picoapi.h"
#include "picoapid.h"
#include "picodata.h"
#include "picoktab.h"
#include "picoknow.h"

#define TRY(f) do { int rc=(f); if(rc!=PICO_OK){fprintf(stderr,"%s: %d\n",#f,rc);return 2;} }while(0)
static int active;
static unsigned words,phones;
static picodata_CharBuffer acoustic_channel;

/* Forward every call unaltered; log only successful values produced by this live engine. */
pico_status_t picodata_mapPAStrToPAIds(picotrns_SimpleTransducer t,picoos_Common c,
    picokfst_FST a,picokfst_FST b,picokfst_FST d,picoos_uchar *xs,picoos_uchar *alphabet,
    picoos_uint8 *out,picoos_int32 cap){
    __typeof__(&picodata_mapPAStrToPAIds) next=dlsym(RTLD_NEXT,"picodata_mapPAStrToPAIds");
    if(!next)abort();
    pico_status_t r=next(t,c,a,b,d,xs,alphabet,out,cap);
    if(active){
        printf("FST\t%d\t%s\t%s\t",r,(char*)alphabet,(char*)xs);
        if(!r)for(int i=0;i<cap && out[i];++i)printf("%02x",out[i]);
        putchar('\n');words++;
    }
    return r;
}
pico_status_t picodata_cbPutItem(picodata_CharBuffer chan,const picoos_uint8 *buf,
                                const picoos_uint16 max,picoos_uint16 *len){
    __typeof__(&picodata_cbPutItem) next=dlsym(RTLD_NEXT,"picodata_cbPutItem");
    if(!next)abort();
    pico_status_t r=next(chan,buf,max,len);
    if(active && !r && *len>=4 && buf[0]==PICODATA_ITEM_PHONE){
        if(!acoustic_channel)acoustic_channel=chan;
        if(chan!=acoustic_channel) { fprintf(stderr,"Unexpected second PAM output channel\n");exit(6); }
        if(buf[3]!=6*buf[2] || *len<4+buf[3]){ fprintf(stderr,"Invalid PAM phone packet\n");exit(6); }
        printf("PAM\t%u",buf[1]);
        for(unsigned i=0;i<buf[2];++i){unsigned off=4+6*i;printf("\t%u",(unsigned)buf[off]+256U*buf[off+1]);}
        putchar('\n');phones++;
    }
    return r;
}
int main(int argc,char **argv){
    if(argc!=4 && argc!=6)return 1;
    int check=!strcmp(argv[1],"check");
    if((check && argc!=4)||(!check && (strcmp(argv[1],"render")||argc!=6)))return 1;
    void *mem=calloc(1,10000000);if(!mem)return 2;
    pico_System sys;pico_Engine eng;pico_Resource res[2];
    const pico_Char *voice=(const pico_Char*)"us";
    TRY(pico_initialize(mem,10000000,&sys));
    TRY(pico_createVoiceDefinition(sys,voice));
    for(int i=0;i<2;i++){
        char name[200];TRY(pico_loadResource(sys,(const pico_Char*)argv[i+2],&res[i]));
        TRY(pico_getResourceName(sys,res[i],name));TRY(pico_addResourceToVoiceDefinition(sys,voice,(const pico_Char*)name));
        printf("RESOURCE\t%s\n",name);
    }
    picorsrc_Voice probe;TRY(picorsrc_createVoice(sys->rm,(const picoos_char*)"us",&probe));
    unsigned pause=picoktab_getPauseID(picoktab_getPhones(probe->kbArray[PICOKNOW_KBID_TAB_PHONES]));
    printf("PAUSE\t%u\n",pause);TRY(picorsrc_releaseVoice(sys->rm,&probe));
    TRY(pico_newEngine(sys,voice,&eng));
    if(!check){
        size_t n=strlen(argv[4])+1;if(n>4096)return 3;
        FILE *out=fopen(argv[5],"wbx");if(!out)return 4;
        pico_Int16 sent;active=1;
        TRY(pico_putTextUtf8(eng,(const pico_Char*)argv[4],(pico_Int16)n,&sent));
        if(sent!=(pico_Int16)n){fprintf(stderr,"Truncated input\n");return 4;}
        unsigned loops=0,total=0;int status;
        do{
            short pcm[1024];pico_Int16 received=0,kind=0;pico_Int32 warnings=0;
            status=pico_getData(eng,pcm,sizeof(pcm),&received,&kind);
            if((status!=PICO_STEP_BUSY && status!=PICO_STEP_IDLE)||++loops>10000)return 5;
            TRY(pico_getNrEngineWarnings(eng,&warnings));
            if(warnings){fprintf(stderr,"native engine warnings: %d\n",(int)warnings);return 5;}
            if(received){
                if(received<0 || received%2 || kind!=PICO_DATA_PCM_16BIT || fwrite(pcm,1,received,out)!=(size_t)received)return 5;
                total+=received/2;
            }
        }while(status==PICO_STEP_BUSY);
        active=0;if(fclose(out))return 6;
        printf("RETURN\t%d\t%u\t%u\t%u\t%u\n",status,total,loops,words,phones);
    }
    TRY(pico_disposeEngine(sys,&eng));TRY(pico_releaseVoiceDefinition(sys,voice));
    for(int i=1;i>=0;i--) {TRY(pico_unloadResource(sys,&res[i]));}
    TRY(pico_terminate(&sys));free(mem);printf("EXIT\t0\n");return 0;
}

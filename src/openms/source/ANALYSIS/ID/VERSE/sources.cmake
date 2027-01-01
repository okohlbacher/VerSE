### the directory name
set(directory source/ANALYSIS/ID/VERSE)

### list all filenames of the directory here
set(sources_list
PeakPreparation.cpp
VerSEAlgorithm.cpp
VerSEHits.cpp
VerSELoading.cpp
VerSEParts.cpp
VerSEPooling.cpp
VerSEProteins.cpp
VerSEReport.cpp
VerSERescoring.cpp
VerSEResources.cpp
VerSEScoring.cpp
VerSESpectra.cpp
)

### add path to the filenames
set(sources)
foreach(i ${sources_list})
	list(APPEND sources ${directory}/${i})
endforeach(i)

### pass source file list to the upper instance
set(OpenMS_sources ${OpenMS_sources} ${sources})

### private (non-installed) headers of this directory
list(APPEND OpenMS_private_headers ${directory}/OmpRootThread.h ${directory}/PeakPreparation.h ${directory}/PeakPreparationKernels.h ${directory}/SpectrumGenerators.h ${directory}/VerSEImpl.h ${directory}/VerSEParts.h)

### source group definition
source_group("Source Files\\ANALYSIS\\ID\\VERSE" FILES ${sources})
set_source_files_properties(${directory}/sources.cmake PROPERTIES HEADER_FILE_ONLY TRUE)

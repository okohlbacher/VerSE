# Inputs of TOPP_VerSE_14: two copies of MZML in OUT_DIR, VerSE_14_a.mzML and the gzipped VerSE_14_b.mzML.gz, and two
# copies of the same name in different folders, VerSE_14_x/same.mzML and VerSE_14_y/same.mzML.
file(COPY_FILE "${MZML}" "${OUT_DIR}/VerSE_14_a.mzML")
file(COPY_FILE "${MZML}" "${OUT_DIR}/VerSE_14_b.mzML")
file(REMOVE "${OUT_DIR}/VerSE_14_b.mzML.gz")
file(ARCHIVE_CREATE OUTPUT "${OUT_DIR}/VerSE_14_b.mzML.gz" PATHS "${OUT_DIR}/VerSE_14_b.mzML" FORMAT raw COMPRESSION GZip)
file(REMOVE "${OUT_DIR}/VerSE_14_b.mzML")
foreach(_dir VerSE_14_x VerSE_14_y)
  file(MAKE_DIRECTORY "${OUT_DIR}/${_dir}")
  file(COPY_FILE "${MZML}" "${OUT_DIR}/${_dir}/same.mzML")
endforeach()

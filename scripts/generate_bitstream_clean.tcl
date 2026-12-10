# ==============================================================================
# generate_bitstream_clean.tcl  (v3 — clears incremental checkpoint reference)
# Forces a FULL clean synthesis (no incremental, no cached DCP)
# ==============================================================================

set project_dir "C:/Users/bikas/Downloads/temp/ProTENS-V_V3.0/vivado_pynq"
set project_name "protensv_pynq"

open_project ${project_dir}/${project_name}.xpr

# --- STEP 0: Disable incremental synthesis BEFORE resetting runs ---
puts ">>> Disabling incremental synthesis..."
set_property STEPS.SYNTH_DESIGN.ARGS.INCREMENTAL_MODE {off} [get_runs synth_1]

# Clear the incremental checkpoint reference so Vivado doesn't look for it
set_property AUTO_INCREMENTAL_CHECKPOINT 0 [get_runs synth_1]
catch {set_property INCREMENTAL_CHECKPOINT {} [get_runs synth_1]}
catch {set_property AUTO_INCREMENTAL_CHECKPOINT.DIRECTORY {} [get_runs synth_1]}

# --- STEP 1: Reset ALL runs ---
puts ">>> Resetting synth_1..."
reset_run synth_1

puts ">>> Resetting impl_1..."
reset_run impl_1

# Reset any OOC runs if they exist
foreach ooc_run [get_runs -filter {IS_SYNTHESIS && NAME != "synth_1"}] {
    puts ">>> Resetting OOC run: $ooc_run"
    reset_run $ooc_run
}

# --- STEP 1b: Delete stale DCP files AFTER reset ---
set utils_dir "${project_dir}/${project_name}.srcs/utils_1"
if {[file exists $utils_dir]} {
    puts ">>> Cleaning utils_1 incremental cache directory"
    file delete -force $utils_dir
}

# Re-clear the checkpoint reference after reset (reset may have re-set it)
catch {set_property INCREMENTAL_CHECKPOINT {} [get_runs synth_1]}
set_property AUTO_INCREMENTAL_CHECKPOINT 0 [get_runs synth_1]
set_property STEPS.SYNTH_DESIGN.ARGS.INCREMENTAL_MODE {off} [get_runs synth_1]

# --- STEP 2: Launch full synthesis ---
puts ">>> Launching CLEAN synthesis (synth_1)..."
launch_runs synth_1 -jobs 4
wait_on_run synth_1

if {[get_property STATUS [get_runs synth_1]] != "synth_design Complete!"} {
    puts "ERROR: Synthesis failed! Status: [get_property STATUS [get_runs synth_1]]"
    exit 1
}
puts ">>> Synthesis complete."

# --- STEP 3: Launch implementation ---
puts ">>> Launching implementation (impl_1)..."
launch_runs impl_1 -to_step write_bitstream -jobs 4
wait_on_run impl_1

if {[get_property PROGRESS [get_runs impl_1]] != "100%"} {
    puts "ERROR: Implementation failed!"
    exit 1
}
puts ">>> Bitstream generation complete."

# --- STEP 4: Copy output files ---
set bit_src "${project_dir}/${project_name}.runs/impl_1/protensv_bd_wrapper.bit"
set hwh_src [glob -nocomplain "${project_dir}/${project_name}.gen/sources_1/bd/protensv_bd/hw_handoff/*.hwh"]
set pynq_dir "C:/Users/bikas/Downloads/temp/ProTENS-V_V3.0/pynq"

if {[file exists $bit_src]} {
    file copy -force $bit_src "${pynq_dir}/protensv.bit"
    puts ">>> Copied bitstream to ${pynq_dir}/protensv.bit"
}

if {[llength $hwh_src] > 0} {
    file copy -force [lindex $hwh_src 0] "${pynq_dir}/protensv.hwh"
    puts ">>> Copied HWH to ${pynq_dir}/protensv.hwh"
}

puts "=============================="
puts ">>> ALL DONE - Clean build complete!"
puts "=============================="

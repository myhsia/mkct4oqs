--[==========================================[--
              Lua Script for MKCT
--]==========================================]--

local clean_data  = false
local run_moments = false
local run_mkct    = false
local push        = false
local scheme      = "basic"
if #arg == 0 then
  clean_data  = true
  run_moments = true
  run_mkct    = true
  push        = true
  scheme      = "full"
else
  for _, flag in ipairs(arg) do
    if     flag == "--moments"          then
      clean_data = true
      run_moments = true
    elseif flag == "--mkct"             then
      run_mkct   = true
    elseif flag == "--push"             then
      push       = true
    elseif flag == "--clean"            then
      clean_data = true
    elseif flag == "--scheme=linear"    then
      scheme      = "linear"
    elseif flag == "--scheme=quadratic" then
      scheme      = "quadratic"
    elseif flag == "--scheme=full"      then
      scheme      = "full"
    elseif flag == "--all"              then
      clean_data  = true
      run_moments = true
      run_mkct    = true
      push        = true
      scheme      = "full"
    end
  end
end

local function format_time(seconds)
  local hours = math.floor(seconds / 3600)
  local mins  = math.floor(seconds % 3600 / 60)
  local secs  = seconds % 60
  return string.format("%02d:%02d:%02d", hours, mins, secs)
end


local model_coupling_linear    = {"01+04-linear_parameter_regimes"}
local model_coupling_quadratic = {"02+03-spin_boson_quad"}
local model_list = {}
if scheme == "linear"    or scheme == "full" then
  table.insert(model_list, model_coupling_linear)
end
if scheme == "quadratic" or scheme == "full" then
  table.insert(model_list, model_coupling_quadratic)
end

-- os.execute("script MKCT.log")
local start_overall = os.time()

-- 0. CLEAN DATA
local clean_cmd = "rm -rf *.log *.dat *.pdf && rm -rf ./cache"
if clean_data then
  for i, path in ipairs(model_list) do
    os.execute(
      string.format("cd %q/output/cache   && " .. clean_cmd, path))
    os.execute(
      string.format("cd %q/output/moments && " .. clean_cmd, path))
    os.execute(
      string.format("cd %q/output/data    && " .. clean_cmd, path))
    os.execute(
      string.format("cd %q/output/figures    && " .. clean_cmd, path))
    --[======================================[--
    os.execute(
      string.format("cd %q/CF-MKCT && " .. clean_cmd, path))
    --]======================================]--
  end
end

-- 1. CALCULATING MOMENTS
if run_moments then
  local start_moments = os.time()
  for i, path in ipairs(model_list) do
    print(string.format("[%02d/%02d] Calculating Moments", i, #model_list))
    os.execute(string.format("cd %q/moments && python main.py", path))
  end
  print("Finished moments. Time used: " ..
        format_time(os.difftime(os.time(), start_moments)))
end

-- 2. MKCT PLOTTING
if run_mkct then
  local start_mkct = os.time()
  for i, path in ipairs(model_list) do
    print(string.format("[%02d/%02d] MKCT Plotting", i, #model_list))
    os.execute(string.format("cd %q/mkct &&    " .. clean_cmd .. " && " ..
                             "python run_mkct.py", path))
    --[======================================[--
    os.execute(string.format("cd %q/CF-MKCT && " .. clean_cmd .. " && "..
                             "python cf.py",       path))
    --]======================================]--
    if push then
      os.execute(string.format("cp %q/mkct/*.pdf ../context/figure/", path))
      --[====================================[--
      os.execute(string.format("cp %q/CF-MKCT/*.pdf ../context/figure/", path))
      --]====================================]--
    end
  end
  print("Finished plotting (MKCT). Time used: " ..
        format_time(os.difftime(os.time(), start_mkct)))
end

-- Final summary
local total_time = os.difftime(os.time(), start_overall)
if run_moments or run_mkct then
  print("\nAll requested tasks completed in " .. format_time(total_time))
end
-- os.execute("exit")

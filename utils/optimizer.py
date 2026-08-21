import numpy as np 
import cvxpy as cp
np.set_printoptions(suppress=True)
import random 
random.seed(10)

def mpc_solver(price_all_loc, water_all_loc, carbon_all_loc,workload_trace, num_ins,
               historical_e_cost,historical_w_cost,historical_c_cost,num_loc,l_0 = 1, l_1 = 100,
                l_2 = 100, max_cap =1, verbose=True, f_type = "MAX",):
 
    y            = cp.Variable([num_loc, num_ins],nonneg = True) # 10 number of data centers

    energy_cost  = cp.sum(cp.multiply(y, price_all_loc)) + historical_e_cost
    water_cost   = cp.sum(cp.multiply(y, water_all_loc), axis=1) + historical_w_cost
    carbon_cost  = cp.sum(cp.multiply(y, carbon_all_loc), axis=1) + historical_c_cost

    if f_type == "MAX":
        # Max Price
        water_cost   = cp.norm(water_cost, p="inf")
        carbon_cost  = cp.norm(carbon_cost, p="inf")
    elif f_type == "AVG":
        # Average Price
        water_cost   = cp.sum(water_cost, axis=0)/num_loc # 10 number of data centers
        carbon_cost  = cp.sum(carbon_cost, axis=0)/num_loc
    else:
        raise NotImplementedError
        
    total_cost   = l_0*energy_cost + l_1*water_cost + l_2*carbon_cost

    constraints = []
    
    for i in range(num_ins):
        for j in range(num_loc):
            constraints += [y[j,i] <= max_cap]

    # for cumulative constraints # discusse with Jianyi on Aug 24th at lab that without this constraint would be okay
    for i in range(num_ins):#1+window, num_ins-1 
        constraints+= [cp.sum(y[:,:i+1])<=cp.sum (workload_trace[:,:i+1]) ]

    constraints += [cp.sum(y) ==  cp.sum(workload_trace)  ]

    objective = cp.Minimize(total_cost)
    prob      = cp.Problem(objective, constraints)
    if verbose: print("Start Solving...")
    prob.solve(verbose = verbose,max_iters=250)
    optimal_cost   = prob.value
    # print(l_0*energy_cost.value,l_1*water_cost.value,l_2*carbon_cost.value)
    return optimal_cost,y.value


def offline_solver_cc(price_all_loc, water_all_loc, carbon_all_loc,
                   workload_trace, num_ins, num_loc,
                   l_0 = 1, l_1 = 100, l_2 = 100, max_cap = 1, 
                   verbose=True, f_type = "MAX"):
    '''
    Solve the offline problem with cumulative workload constraint
    Args:
        price_all_loc   : Energy price of all locations [10, num_ins]
        water_all_loc   : Water WUE of all locations [10, num_ins]
        carbon_all_loc  : Carbon consumption of all places [10, num_ins]
        workload_trace  : Workload trace
        num_ins         : Number of timesteps to solve
    Return:
        optimal_cost:,y:
    '''
    y            = cp.Variable([num_loc, num_ins],nonneg = True) # 10 number of data centers

    energy_cost  = cp.sum(cp.multiply(y, price_all_loc))
    water_cost   = cp.sum(cp.multiply(y, water_all_loc), axis=1)
    carbon_cost  = cp.sum(cp.multiply(y, carbon_all_loc), axis=1)

    if f_type == "MAX":
        # Max Price
        water_cost   = cp.norm(water_cost, p="inf")
        carbon_cost  = cp.norm(carbon_cost, p="inf")
    elif f_type == "AVG":
        # Average Price
        water_cost   = cp.sum(water_cost, axis=0)/num_loc # 10 number of data centers
        carbon_cost  = cp.sum(carbon_cost, axis=0)/num_loc
    else:
        raise NotImplementedError
        
    total_cost   = l_0*energy_cost + l_1*water_cost + l_2*carbon_cost

    constraints = []
    
    for i in range(num_ins):
        for j in range(num_loc):
            constraints += [y[j,i] <= max_cap]

    # for cumulative constraints # discusse with Jianyi on Aug 24th at lab that without this constraint would be okay
    for i in range(num_ins):
        constraints+= [cp.sum(y[:,:i+1])<=cp.sum (workload_trace[:,:i+1]) ]


    constraints += [cp.sum(y) ==  cp.sum(workload_trace)  ]

    objective = cp.Minimize(total_cost)
    prob      = cp.Problem(objective, constraints)
    if verbose:
        print("Start Solving...",' Max Iter: ',250)
    prob.solve(verbose = verbose,max_iters=250)
    optimal_cost   = prob.value
    print(l_0*energy_cost.value,l_1*water_cost.value,l_2*carbon_cost.value)

    return optimal_cost,y.value


def add_noise(data, percentage_error,is_wl = False):# 1-24
    true_average = np.mean(data)
    # true_means = np.mean(data.T, axis=0)
    # print(true_means)
    noise_vector = percentage_error * true_average#.1,.2,.3,.4-.7
    error = np.random.normal(0, noise_vector, size=data.shape)
    noisy_data = data+ error#np.random.normal(0, noise, size=data.shape)# 10, 457
    print(np.mean(noisy_data),np.std(noisy_data))

    if(is_wl):
        noisy_data = np.clip(noisy_data,0, 10)  # Clip values to the valid range (0-255 for images)
    else:
        noisy_data = np.clip(noisy_data,0, None)  # Clip values to the valid range (0-255 for images)

    return noisy_data



def evaluate_single(action_mask, price_all_loc):
    '''
    Evaluate the price of single resource
    '''
    # price_tensor  = price_all_loc.reshape([10,1,-1])
    price_res     = np.multiply(price_all_loc, action_mask)
    price_res     = price_res.sum(axis=(1))
    
    return price_res

def evaluate_total(action_mask, price_all_loc, carbon_all_loc, 
                   water_all_loc, l_1, l_2, 
                   verbose = True, l_0 = 1):
    '''
    Evaluate the total cost of the policy
    '''    
    price_res   = evaluate_single(action_mask, price_all_loc)
    carbon_res  = evaluate_single(action_mask, carbon_all_loc)
    water_res   = evaluate_single(action_mask, water_all_loc)
    
    
    price_cost  = l_0*np.sum(price_res)
    water_cost  = l_1*np.linalg.norm(water_res, ord=np.inf)
    carbon_cost = l_2*np.linalg.norm(carbon_res, ord=np.inf)
    
    total_cost  = price_cost + carbon_cost + water_cost
    
    if verbose:
        print("Electric price  :  {:.3f}".format(price_cost))
        print("Total water     :  {:.3f}".format(water_cost))
        print("Total carbon    :  {:.3f}".format(carbon_cost))
        print("-----")
        print("Overall Cost    :  {:.3f}".format(total_cost))
    
    return total_cost


def distribute_rem_wl(data,remwl,max_cap):
    i  = 0
    while remwl!=0:
        # print(data.shape)
        if(i>=data.shape[1]):
            break
        data[0,i]+= remwl
        if(data[0,i]>max_cap):
            remwl = data[0,i]  - max_cap
            data[0,i]  = max_cap
            i+=1
            # print(remwl)
        else:
            remwl = 0
    return data,remwl   


def mpc_allocation(l0,l1,l2,f_type,price,water,carbon,workload,
                   workload_trace,price_all_loc,water_all_loc,carbon_all_loc,num_loc):
    optimal_action_off = []
    historical_e_cost = 0
    historical_w_cost = np.zeros(num_loc)
    historical_c_cost = np.zeros(num_loc)
    action_sum = 0
    rem_t = 0
    for i in range(workload_trace.shape[1]):
        rem_wl = np.sum(workload_trace[:,:i]) - action_sum+rem_t
        workload[i],rem_t =  distribute_rem_wl(workload[i] ,rem_wl,num_loc)
        optimal_cost,y = mpc_solver(price[i], water[i],carbon[i],workload[i],price[i].shape[1],
                                    historical_e_cost,historical_w_cost,historical_c_cost,num_loc,
                                    verbose=False,l_0 = l0, l_1 = l1, l_2 = l2,f_type = f_type)
        if(y is None):
            print(np.sum(workload[i]),workload[i],i)
        historical_e_cost += np.sum(np.multiply(y[:,0],price_all_loc[:,i])) # single value 
        historical_w_cost += np.multiply(y[:,0],water_all_loc[:,i]) #[10,0:i-1]
        historical_c_cost += np.multiply(y[:,0],carbon_all_loc[:,i])##[10,0:i-1]
        action_sum += np.sum(y[:,0])
        optimal_action_off.append(y[:,0])
    optimal_action_off = np.stack(optimal_action_off,axis = 1)
    return optimal_action_off


def get_const_predicted_data_for_GLB(data,window,const):
    predicted_data_array = []
    predicted_data = np.full((data.shape[0],window),const)
    # print(predicted_data)
    for i in range(data.shape[1]):
        if((i+window) > (data.shape[1]-1)):  
            length = data.shape[1]-1-i-1
            future_data =predicted_data[:,0:length+1]
        else:
            future_data = predicted_data
        # print(future_data.shape)
        combined_data = np.concatenate([data[:,[i]],future_data],axis = 1)
        predicted_data_array.append(combined_data)
    return predicted_data_array



def add_noise(data, percentage_error,max_cap,is_wl = False,):# 1-24
    true_average = np.mean(data)
    # true_means = np.mean(data.T, axis=0)
    # print(true_means)
    noise_vector = percentage_error * true_average#.1,.2,.3,.4-.7
    error = np.random.normal(0, noise_vector, size=data.shape)
    noisy_data = data+ error#np.random.normal(0, noise, size=data.shape)# 10, 457
    print(np.mean(noisy_data),np.std(noisy_data))

    if(is_wl):
        noisy_data = np.clip(noisy_data,0, max_cap)  # Clip values to the valid range (0-255 for images)
    else:
        noisy_data = np.clip(noisy_data,0, None)  # Clip values to the valid range (0-255 for images)

    return noisy_data


def mpc_without_prediction(l0,l1,l2,f_type,price,water,carbon,workload,
                            workload_trace,price_all_loc,water_all_loc,carbon_all_loc,num_loc):
    optimal_action_off = []
    historical_e_cost = 0
    historical_w_cost = np.zeros(num_loc)
    historical_c_cost = np.zeros(num_loc)
    action_sum = 0
    rem_t = 0
    for i in range(workload_trace.shape[1]):
        rem_wl = np.sum(workload_trace[:,:i]) - action_sum + rem_t
        workload[:,i]+=rem_wl
        if(workload[:,i]>num_loc):
            rem_t = workload[:,i] - num_loc
            workload[:,i] = num_loc
        optimal_cost,y = mpc_solver(price[:,[i]], water[:,[i]],carbon[:,[i]],workload[:,[i]],price[:,[i]].shape[1],
                                    historical_e_cost,historical_w_cost,historical_c_cost,num_loc,
                                    verbose=False,l_0 = l0, l_1 = l1, l_2 = l2,f_type = f_type)
        if(y is None):
            print(np.sum(workload[i]),workload[i],i)
        historical_e_cost += np.sum(np.multiply(y[:,0],price_all_loc[:,i])) # single value 
        historical_w_cost += np.multiply(y[:,0],water_all_loc[:,i]) #[10,0:i-1]
        historical_c_cost += np.multiply(y[:,0],carbon_all_loc[:,i])##[10,0:i-1]

        action_sum += np.sum(y[:,0])
        optimal_action_off.append(y[:,0])
    optimal_action_off = np.stack(optimal_action_off,axis = 1)
    return optimal_action_off


def compute_cost(action,l1,l2,price_all_loc,water_all_loc,carbon_all_loc):

    price_res   = evaluate_single(action, price_all_loc)
    water_res   = evaluate_single(action, water_all_loc)
    carbon_res  = evaluate_single(action, carbon_all_loc)

    price_cost  = np.sum(price_res)
    water_cost  = l1*np.linalg.norm(water_res, ord=np.inf)
    carbon_cost = l2*np.linalg.norm(carbon_res, ord=np.inf)
    total_cost  = price_cost + carbon_cost + water_cost
    # print(price_cost,water_cost,carbon_cost)
    return total_cost,np.max(price_res),np.mean(price_res),np.max(water_res),\
        np.mean(water_res),np.max(carbon_res),np.mean(carbon_res),price_cost



def get_exact_predicted_data_for_GLB(data,window_size):
    predicted_data_array = []
    for i in range(data.shape[1]): #124,4 [122-124]+4 = 126
        if((i+window_size) > (data.shape[1]-1)):  
            future_data = data[:,i+1:]
        else:
            future_data = data[:,i+1:i+window_size+1]
            
        combined_data = np.concatenate([data[:,[i]],future_data],axis = 1)
        predicted_data_array.append(combined_data)
    return predicted_data_array


def get_predicted_data(data,noisy_data,window_size):
    predicted_data_array = []
    for i in range(data.shape[1]):
        if((i+window_size) > (data.shape[1]-1)):  
            future_data = noisy_data[:,i+1:]
        else:
            future_data = noisy_data[:,i+1:i+window_size+1]
        combined_data = np.concatenate([data[:,[i]],future_data],axis = 1)
        predicted_data_array.append(combined_data)
    return predicted_data_array